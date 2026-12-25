import {
  type ChangeEvent,
  type RefObject,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { drawChartCanvas } from "./ChartCanvasRenderer";
import {
  advanceGameTime,
  createGameState,
  finalizeGame,
  keyToLane,
  pressLane,
  releaseLane,
  resetGameForSeek,
  summarizeGame,
  type GameState,
  type GameSummary,
  type Judgment,
  type LaneIndex,
  type LetterGrade,
} from "./GameEngine";
import {
  clampAudioSeekSec,
  createSilentClock,
  readSilentClockSec,
  resolveSilentFallbackStartSec,
  startSilentClock,
  stopSilentClock,
  type SilentClockState,
} from "./PlaybackClock";
import { buildStepManiaZip } from "./SmPackager";
import {
  parseSm,
  primaryBpm,
  timeSecToBeat,
  type DifficultyName,
  type ParsedChart,
  type ParsedSimfile,
} from "./SmParser";

export type StudioPlayMode = "watch" | "play";

export interface ChartPreviewerProps {
  title: string;
  smText: string;
  audioUrl: string;
  audioFilename: string;
  audioBlob?: Blob | null;
  bannerUrl?: string;
  backgroundUrl?: string;
  bannerData?: Uint8Array | null;
  backgroundData?: Uint8Array | null;
  jacketData?: Uint8Array | null;
  jacketFilename?: string;
  defaultDifficulty?: DifficultyName;
  onDifficultyChange?: (difficulty: DifficultyName) => void;
  playMode?: StudioPlayMode;
  onPlayModeChange?: (mode: StudioPlayMode) => void;
  onPlayingChange?: (playing: boolean) => void;
  onStatusToast?: (msg: string) => void;
  downloadTriggerRef?: RefObject<(() => void) | null>;
  onDownloadingChange?: (downloading: boolean) => void;
  hideDesktopExport?: boolean;
}

const MIN_SPEED = 0.5;
const MAX_SPEED = 4.0;
const SPEED_STEP = 0.25;
const DEFAULT_SPEED = 1.5;
const DEFAULT_VOLUME = 0.8;
const TARGET_FIRST_NOTE_RUNWAY_SEC = 1.5;

function computeLeadInSec(chart: ParsedChart | undefined): number {
  const firstNote = chart?.notes.find((n) => n.kind !== "mine");
  if (!firstNote) return 0;
  return Math.max(0, TARGET_FIRST_NOTE_RUNWAY_SEC - firstNote.timeSec);
}

function needsAudioReload(audio: HTMLAudioElement): boolean {
  return (
    Boolean(audio.error) ||
    (audio.readyState === 0 && audio.networkState !== HTMLMediaElement.NETWORK_LOADING)
  );
}

function clampSpeed(value: number): number {
  const snapped = Math.round(value / SPEED_STEP) * SPEED_STEP;
  return Math.min(MAX_SPEED, Math.max(MIN_SPEED, snapped));
}

function formatSpeed(speed: number): string {
  return Number.isInteger(speed * 2) ? `${speed.toFixed(1)}x` : `${speed.toFixed(2)}x`;
}

const MOBILE_DIFF_LABELS: Record<DifficultyName, string> = {
  Beginner: "Beg",
  Easy: "Easy",
  Medium: "Med",
  Hard: "Hard",
  Challenge: "Chal",
};

const DIFFICULTY_STYLES: Record<
  DifficultyName,
  { active: string; hover: string }
> = {
  Beginner: {
    active: "border-[#38BDF8] bg-[#38BDF8]/20 text-[#38BDF8]",
    hover: "hover:border-[#38BDF8]/50 hover:text-[#BAE6FD]",
  },
  Easy: {
    active: "border-[#22C55E] bg-[#22C55E]/20 text-[#4ADE80]",
    hover: "hover:border-[#22C55E]/50 hover:text-[#BBF7D0]",
  },
  Medium: {
    active: "border-[#F59E0B] bg-[#F59E0B]/20 text-[#FBBF24]",
    hover: "hover:border-[#F59E0B]/50 hover:text-[#FDE68A]",
  },
  Hard: {
    active: "border-[#FF3B5C] bg-[#FF3B5C]/20 text-[#FF5C77]",
    hover: "hover:border-[#FF3B5C]/50 hover:text-[#FECDD3]",
  },
  Challenge: {
    active: "border-[#A855F7] bg-[#A855F7]/20 text-[#C084FC]",
    hover: "hover:border-[#A855F7]/50 hover:text-[#E9D5FF]",
  },
};

const PAD_META: ReadonlyArray<{
  col: LaneIndex;
  rotateDeg: number;
  ariaLabel: string;
  title: string;
}> = [
  {
    col: 0,
    rotateDeg: 180,
    ariaLabel: "Left arrow panel",
    title: "Left arrow or D",
  },
  {
    col: 1,
    rotateDeg: 90,
    ariaLabel: "Down arrow panel",
    title: "Down arrow or F",
  },
  {
    col: 2,
    rotateDeg: -90,
    ariaLabel: "Up arrow panel",
    title: "Up arrow or J",
  },
  {
    col: 3,
    rotateDeg: 0,
    ariaLabel: "Right arrow panel",
    title: "Right arrow or K",
  },
];

function PadArrowSvg({ rotateDeg }: { rotateDeg: number }) {
  return (
    <svg
      width="22"
      height="22"
      viewBox="-16 -16 32 32"
      aria-hidden="true"
      className="w-5 h-5 pointer-events-none shrink-0"
      style={{ transform: `rotate(${rotateDeg}deg)` }}
    >
      <path
        d="M 13 0 L 0 -12 L -3.5 -8.5 L 2.5 -3.5 L -12 -3.5 L -12 3.5 L 2.5 3.5 L -3.5 8.5 L 0 12 Z"
        fill="currentColor"
        stroke="rgba(6, 8, 12, 0.7)"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path
        d="M 7 0 L 0 -6.4 L -1.8 -4.5 L 1.4 -1.8 L -6.4 -1.8 L -6.4 1.8 L 1.4 1.8 L -1.8 4.5 L 0 6.4 Z"
        fill="rgba(255, 255, 255, 0.34)"
      />
    </svg>
  );
}

function formatSignedOffsetMs(ms: number): string {
  const rounded = Math.round(ms);
  if (rounded > 0) return `+${rounded} ms`;
  if (rounded < 0) return `${rounded} ms`;
  return "0 ms";
}

const GRADE_COLORS: Record<LetterGrade, string> = {
  S: "text-[#38BDF8] border-[#38BDF8]/50 bg-[#38BDF8]/15",
  A: "text-[#10B981] border-[#10B981]/50 bg-[#10B981]/15",
  B: "text-[#60A5FA] border-[#60A5FA]/50 bg-[#60A5FA]/15",
  C: "text-[#F59E0B] border-[#F59E0B]/50 bg-[#F59E0B]/15",
  D: "text-[#FF3B5C] border-[#FF3B5C]/50 bg-[#FF3B5C]/15",
};

function formatSec(sec: number): string {
  const clamped = Math.max(0, Math.floor(sec));
  const mm = Math.floor(clamped / 60);
  const ss = String(clamped % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

export default function ChartPreviewer({
  title,
  smText,
  audioUrl,
  audioFilename,
  audioBlob,
  bannerUrl,
  backgroundUrl,
  bannerData = null,
  backgroundData = null,
  jacketData = null,
  jacketFilename,
  defaultDifficulty = "Challenge",
  onDifficultyChange,
  playMode,
  onPlayModeChange,
  onPlayingChange,
  onStatusToast,
  downloadTriggerRef,
  onDownloadingChange,
  hideDesktopExport = false,
}: ChartPreviewerProps) {
  const simfile: ParsedSimfile = useMemo(() => parseSm(smText), [smText]);
  const [selectedDiff, setSelectedDiff] =
    useState<DifficultyName>(defaultDifficulty);
  const [internalMode, setInternalMode] = useState<StudioPlayMode>("watch");
  const mode: StudioPlayMode = playMode ?? internalMode;

  const [speed, setSpeed] = useState<number>(DEFAULT_SPEED);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isMuted, setIsMuted] = useState(true);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [downloading, setDownloading] = useState(false);
  const [resultsSummary, setResultsSummary] = useState<GameSummary | null>(
    null,
  );
  const [volume, setVolume] = useState<number>(DEFAULT_VOLUME);
  const [volumeAdjustable, setVolumeAdjustable] = useState<boolean>(true);

  const canvasContainerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const padBtnRefs = useRef<
    [
      HTMLButtonElement | null,
      HTMLButtonElement | null,
      HTMLButtonElement | null,
      HTMLButtonElement | null,
    ]
  >([null, null, null, null]);
  const padJudgeTimersRef = useRef<
    [number | null, number | null, number | null, number | null]
  >([null, null, null, null]);
  const canvasPointersRef = useRef<Map<number, LaneIndex>>(new Map());
  const rafRef = useRef<number>(0);
  const lastUiTimeRef = useRef<number>(0);
  const renderFrameRef = useRef<() => void>(() => {});
  const isPlayingRef = useRef<boolean>(false);
  const modeRef = useRef<StudioPlayMode>(mode);
  const clockRef = useRef({
    lastAudioTime: 0,
    lastPerfMs: 0,
    lastReturned: 0,
    wasPlaying: false,
  });
  const laneSourcesRef = useRef<
    [Set<string>, Set<string>, Set<string>, Set<string>]
  >([new Set(), new Set(), new Set(), new Set()]);
  const isMountedRef = useRef<boolean>(true);
  const lastTrackKeyRef = useRef<string>(`${audioUrl}\0${smText}`);
  const lastAudioUrlRef = useRef<string>(audioUrl);
  const playIntentRef = useRef<number>(0);
  const fadeRafRef = useRef<number>(0);
  const primingIntentRef = useRef<number>(0);
  const preRollRef = useRef<{
    active: boolean;
    atRest: boolean;
    startPerfMs: number;
    remainingSec: number;
    totalSec: number;
    intent: number;
    fadeOnStart: boolean;
    autoplayFallback: boolean;
  }>({
    active: false,
    atRest: false,
    startPerfMs: 0,
    remainingSec: 0,
    totalSec: 0,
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
  const activeChartDurationRef = useRef<number>(0);
  const onStatusToastRef = useRef(onStatusToast);
  onStatusToastRef.current = onStatusToast;
  const togglePlaybackRef = useRef<() => Promise<void>>(async () => {});
  const toggleMuteRef = useRef<() => void>(() => {});
  const startFromBeginningRef = useRef<() => Promise<void>>(async () => {});

  const clearPreRoll = useCallback(() => {
    const pr = preRollRef.current;
    pr.active = false;
    pr.atRest = false;
    pr.startPerfMs = 0;
    pr.remainingSec = 0;
    pr.totalSec = 0;
    pr.fadeOnStart = false;
    pr.autoplayFallback = false;
  }, []);

  const clearSilentClock = useCallback(() => {
    stopSilentClock(silentClockRef.current);
    pendingAudioSeekRef.current = null;
  }, []);

  const bumpPlayIntent = useCallback((): number => {
    playPendingRef.current = false;
    return ++playIntentRef.current;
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
      if (audio.readyState >= 1) {
        try {
          audio.currentTime = clamped;
          pendingAudioSeekRef.current = null;
        } catch {
          // Retry on canplay only if media hasn't reached HAVE_FUTURE_DATA yet; never trap forever
          pendingAudioSeekRef.current = audio.readyState < 3 ? clamped : null;
        }
      } else {
        pendingAudioSeekRef.current = clamped;
      }
    },
    [],
  );

  const flushPendingAudioSeek = useCallback((audio: HTMLAudioElement) => {
    if (pendingAudioSeekRef.current === null) return;
    const target = clampAudioSeekSec(pendingAudioSeekRef.current, audio.duration);
    try {
      audio.currentTime = target;
      pendingAudioSeekRef.current = null;
    } catch {
      if (audio.readyState >= 3) {
        pendingAudioSeekRef.current = null;
      }
    }
  }, []);

  const parkAtStart = useCallback((leadInSec: number, totalLeadInSec?: number) => {
    const pr = preRollRef.current;
    const validLeadIn = leadInSec > 0.02 ? leadInSec : 0;
    pr.active = false;
    pr.atRest = validLeadIn > 0;
    pr.startPerfMs = 0;
    pr.remainingSec = validLeadIn;
    pr.totalSec =
      totalLeadInSec !== undefined && totalLeadInSec > validLeadIn
        ? totalLeadInSec
        : validLeadIn;
    pr.intent = playIntentRef.current;
    pr.fadeOnStart = false;
    pr.autoplayFallback = false;
  }, []);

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
        setVolumeAdjustable(canAdjust);
        audio.volume = canAdjust ? volumeRef.current : 1;
      } catch {
        setVolumeAdjustable(false);
      }
    }
    return () => {
      isMountedRef.current = false;
      stopVolumeFade(false);
      for (let c = 0; c < 4; c++) {
        const timer = padJudgeTimersRef.current[c];
        if (timer !== null) {
          window.clearTimeout(timer);
          padJudgeTimersRef.current[c] = null;
        }
      }
    };
  }, [stopVolumeFade]);

  useEffect(() => {
    onPlayingChange?.(isPlaying);
  }, [isPlaying, onPlayingChange]);

  const activeChart: ParsedChart | undefined = useMemo(() => {
    return (
      simfile.charts.find((c) => c.difficulty === selectedDiff) ??
      simfile.charts[simfile.charts.length - 1]
    );
  }, [simfile.charts, selectedDiff]);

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

  const setPadVisualActive = useCallback((col: LaneIndex, active: boolean) => {
    const btn = padBtnRefs.current[col];
    if (btn) {
      btn.dataset.active = active ? "true" : "false";
    }
  }, []);

  const clearPadJudgeFlash = useCallback((col: LaneIndex) => {
    const timer = padJudgeTimersRef.current[col];
    if (timer !== null) {
      window.clearTimeout(timer);
      padJudgeTimersRef.current[col] = null;
    }
    const btn = padBtnRefs.current[col];
    if (btn) {
      delete btn.dataset.judge;
    }
  }, []);

  const flashPadJudgment = useCallback(
    (col: LaneIndex, judgment: Judgment) => {
      if (judgment === "miss") return;
      const btn = padBtnRefs.current[col];
      if (!btn) return;
      const prevTimer = padJudgeTimersRef.current[col];
      if (prevTimer !== null) {
        window.clearTimeout(prevTimer);
      }
      btn.dataset.judge = judgment;
      padJudgeTimersRef.current[col] = window.setTimeout(() => {
        padJudgeTimersRef.current[col] = null;
        const curBtn = padBtnRefs.current[col];
        if (curBtn) {
          delete curBtn.dataset.judge;
        }
      }, 170);
    },
    [],
  );

  const releaseAllInputs = useCallback(() => {
    canvasPointersRef.current.clear();
    for (let c = 0; c < 4; c++) {
      const col = c as LaneIndex;
      laneSourcesRef.current[col].clear();
      releaseLane(gameStateRef.current, col);
      setPadVisualActive(col, false);
      clearPadJudgeFlash(col);
    }
  }, [clearPadJudgeFlash, setPadVisualActive]);

  // Unlock media element inside a user gesture so post-lead-in audio.play() succeeds on mobile Safari too
  const primeAudioInGesture = useCallback(
    (audio: HTMLAudioElement, expectedIntent: number) => {
      if (needsAudioReload(audio)) {
        audio.load();
      }
      primingIntentRef.current = expectedIntent;
      audio.muted = true;
      void audio
        .play()
        .then(() => {
          const shouldPause =
            primingIntentRef.current === expectedIntent &&
            (!isPlayingRef.current || preRollRef.current.active);
          if (shouldPause) {
            audio.pause();
            if (
              playIntentRef.current === expectedIntent ||
              preRollRef.current.atRest
            ) {
              audio.currentTime = 0;
            }
          }
        })
        .catch(() => {})
        .finally(() => {
          if (primingIntentRef.current === expectedIntent) {
            primingIntentRef.current = 0;
            if (audioRef.current) {
              audioRef.current.muted = isMutedRef.current;
            }
          }
        });
    },
    [],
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
      clockRef.current = {
        lastAudioTime: startSec,
        lastPerfMs: nowMs,
        lastReturned: startSec,
        wasPlaying: false,
      };
      isPlayingRef.current = true;
      setIsPlaying(true);
    },
    [],
  );

  const applyMuted = useCallback(
    (muted: boolean, explicitUser = false) => {
      if (explicitUser) {
        userMutePrefRef.current = muted;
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
        if (audio) {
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
        primingIntentRef.current = 0;
        if (needsAudioReload(audio)) {
          audio.load();
        }
        seekAudioSafely(audio, handoffSec);
        clockRef.current = {
          lastAudioTime: handoffSec,
          lastPerfMs: nowMs,
          lastReturned: handoffSec,
          wasPlaying: false,
        };
        audio.volume = volumeRef.current;
        audio.muted = false;
        setIsMuted(false);
        void audio
          .play()
          .then(() => {
            if (!isMountedRef.current || playIntentRef.current !== intent) {
              return;
            }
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
        primeAudioInGesture(audio, preRollRef.current.intent);
      } else if (audio && primingIntentRef.current === 0) {
        audio.muted = muted;
      }
      setIsMuted(muted);
    },
    [
      bumpPlayIntent,
      engageSilentWatchFallback,
      getLoopDurationSec,
      primeAudioInGesture,
      seekAudioSafely,
    ],
  );

  const attemptAutoplay = useCallback(
    async (
      audio: HTMLAudioElement,
      expectedIntent: number,
      startMuted: boolean,
    ) => {
      primingIntentRef.current = 0;
      stopSilentClock(silentClockRef.current);
      if (audio.error) {
        audio.load();
      }
      audio.volume = volumeRef.current;
      audio.muted = startMuted;
      isMutedRef.current = startMuted;
      setIsMuted(startMuted);
      try {
        await audio.play();
        if (
          !isMountedRef.current ||
          playIntentRef.current !== expectedIntent
        ) {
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
    },
    [engageSilentWatchFallback],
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
      primingIntentRef.current = 0;
      audio.currentTime = 0;
      if (autoplayFallback) {
        void attemptAutoplay(audio, expectedIntent, isMutedRef.current);
        return;
      }
      if (needsAudioReload(audio)) {
        audio.load();
      }
      audio.muted = isMutedRef.current;
      audio.volume = fadeOnStart ? 0 : volumeRef.current;
      void audio
        .play()
        .then(() => {
          if (
            !isMountedRef.current ||
            playIntentRef.current !== expectedIntent
          ) {
            return;
          }
          isMutedRef.current = audio.muted;
          setIsMuted(audio.muted);
          isPlayingRef.current = true;
          setIsPlaying(true);
          if (fadeOnStart) {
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
          audio.volume = volumeRef.current;
          isPlayingRef.current = false;
          setIsPlaying(false);
          onStatusToastRef.current?.(
            modeRef.current === "play"
              ? "Press Start to begin this song."
              : "Press Play to begin this song.",
          );
        });
    },
    [attemptAutoplay, startVolumeFadeIn],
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
      },
    ) => {
      applyMuted(opts.muted);
      if (leadInSec <= 0.02) {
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
      const existingTotal = pr.totalSec > leadInSec ? pr.totalSec : leadInSec;
      pr.active = true;
      pr.atRest = false;
      pr.startPerfMs = performance.now();
      pr.remainingSec = leadInSec;
      pr.totalSec = existingTotal;
      pr.intent = expectedIntent;
      pr.fadeOnStart = opts.fadeOnStart;
      pr.autoplayFallback = opts.autoplayFallback;
      isPlayingRef.current = true;
      setIsPlaying(true);

      if (opts.primeAudio) {
        primeAudioInGesture(audio, expectedIntent);
      }
    },
    [applyMuted, clearPreRoll, launchAudioAtZero, primeAudioInGesture],
  );

  const peekPlaybackTimeSec = useCallback(
    (nowMs: number): number => {
      const audio = audioRef.current;
      if (!audio) return 0;
      const pr = preRollRef.current;
      if (pr.active) {
        const elapsed = Math.max(0, (nowMs - pr.startPerfMs) / 1000);
        return -pr.remainingSec + elapsed;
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
      const raw = audio.currentTime;
      const clock = clockRef.current;
      if (audio.paused || audio.ended) {
        clock.lastAudioTime = raw;
        clock.lastPerfMs = nowMs;
        clock.lastReturned = raw;
        clock.wasPlaying = false;
        return raw;
      }
      const rate = audio.playbackRate || 1;
      // Only extrapolate smoothly when media has buffered playback data (HAVE_FUTURE_DATA = 3)
      const canExtrapolate = audio.readyState >= 3;

      if (!clock.wasPlaying) {
        clock.lastAudioTime = raw;
        clock.lastPerfMs = nowMs;
        clock.lastReturned = raw;
        clock.wasPlaying = true;
        return raw;
      }

      if (raw !== clock.lastAudioTime) {
        clock.lastAudioTime = raw;
        clock.lastPerfMs = nowMs;
        // Preserve monotonicity against tiny negative audio-tick jitter, while honoring real seeks
        if (raw < clock.lastReturned && clock.lastReturned - raw < 0.15) {
          return clock.lastReturned;
        }
        clock.lastReturned = raw;
        return raw;
      }

      if (!canExtrapolate) {
        return clock.lastReturned;
      }
      const extrapolated = Math.min(
        0.05,
        Math.max(0, (nowMs - clock.lastPerfMs) / 1000),
      );
      const candidate = raw + extrapolated * rate;
      if (candidate > clock.lastReturned) {
        clock.lastReturned = candidate;
      }
      return clock.lastReturned;
    },
    [getLoopDurationSec],
  );

  const flushPreRollIfDue = useCallback(
    (nowMs: number): number => {
      const audio = audioRef.current;
      const pr = preRollRef.current;
      if (audio && pr.active) {
        const elapsed = Math.max(0, (nowMs - pr.startPerfMs) / 1000);
        const t = -pr.remainingSec + elapsed;
        if (t < 0) {
          return t;
        }
        const { intent, fadeOnStart, autoplayFallback } = pr;
        clearPreRoll();
        clockRef.current = {
          lastAudioTime: 0,
          lastPerfMs: nowMs,
          lastReturned: 0,
          wasPlaying: false,
        };
        launchAudioAtZero(audio, intent, fadeOnStart, autoplayFallback);
        return 0;
      }
      return peekPlaybackTimeSec(nowMs);
    },
    [clearPreRoll, launchAudioAtZero, peekPlaybackTimeSec],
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
    const trackKey = `${audioUrl}\0${smText}`;
    const isTrackChange = lastTrackKeyRef.current !== trackKey;
    gameStateRef.current = createGameState(activeChart?.notes ?? []);
    if (!isTrackChange) {
      const parkedAtStart =
        !isPlayingRef.current &&
        pendingAudioSeekRef.current === null &&
        (preRollRef.current.atRest || (audioRef.current?.currentTime ?? 0) <= 0.02);
      if (parkedAtStart) {
        parkAtStart(computeLeadInSec(activeChart));
      } else {
        const t = getEffectiveResetTime();
        if (t > 0.1) {
          resetGameForSeek(gameStateRef.current, t);
        }
      }
    }
    releaseAllInputs();
    setResultsSummary(null);
    if (!isTrackChange) {
      renderFrameRef.current();
    }
  }, [
    activeChart,
    audioUrl,
    smText,
    getEffectiveResetTime,
    parkAtStart,
    releaseAllInputs,
  ]);

  const handleSelectDifficulty = useCallback(
    (nextDiff: DifficultyName) => {
      if (nextDiff === activeChart?.difficulty) return;
      if (modeRef.current === "play") {
        bumpPlayIntent();
        primingIntentRef.current = 0;
        stopVolumeFade(true);
        clearSilentClock();
        const audio = audioRef.current;
        if (audio) {
          audio.pause();
          audio.currentTime = 0;
        }
        clockRef.current = {
          lastAudioTime: 0,
          lastPerfMs: performance.now(),
          lastReturned: 0,
          wasPlaying: false,
        };
        const nextChart = simfile.charts.find((c) => c.difficulty === nextDiff);
        parkAtStart(computeLeadInSec(nextChart));
        isPlayingRef.current = false;
        setIsPlaying(false);
        setCurrentTime(0);
        lastUiTimeRef.current = 0;
        setResultsSummary(null);
        releaseAllInputs();
      }
      setSelectedDiff(nextDiff);
    },
    [
      activeChart?.difficulty,
      bumpPlayIntent,
      clearSilentClock,
      parkAtStart,
      releaseAllInputs,
      simfile.charts,
      stopVolumeFade,
    ],
  );

  // Reset cleanly on mount & track switch with consistent lead-in across every song:
  // - Watch mode autoplays with uniform lead-in (muted on initial page open)
  // - Play Along mode never auto-starts (including when switching songs); parks at lead-in start and waits for Space / Start
  useEffect(() => {
    const expectedIntent = bumpPlayIntent();
    const audioUrlChanged = lastAudioUrlRef.current !== audioUrl;
    lastTrackKeyRef.current = `${audioUrl}\0${smText}`;
    lastAudioUrlRef.current = audioUrl;

    const audio = audioRef.current;
    const mutedNow = userMutePrefRef.current ?? (modeRef.current === "watch");
    const nextLeadIn = activeLeadInRef.current;
    primingIntentRef.current = 0;
    stopVolumeFade(true);
    clearPreRoll();
    clearSilentClock();
    if (audio) {
      audio.pause();
      if (audioUrlChanged) {
        audio.load();
      }
      audio.currentTime = 0;
      audio.muted = mutedNow;
    }
    isMutedRef.current = mutedNow;
    clockRef.current = {
      lastAudioTime: 0,
      lastPerfMs: performance.now(),
      lastReturned: 0,
      wasPlaying: false,
    };
    isPlayingRef.current = false;
    setIsPlaying(false);
    setIsMuted(mutedNow);
    setCurrentTime(0);
    setDuration(activeChart?.durationSec ?? 0);
    setResultsSummary(null);
    lastUiTimeRef.current = 0;
    resetGameForSeek(gameStateRef.current, 0);
    releaseAllInputs();

    if (audio && modeRef.current === "watch") {
      beginPlaybackWithLeadIn(audio, nextLeadIn, expectedIntent, {
        muted: mutedNow,
        fadeOnStart: false,
        autoplayFallback: true,
        primeAudio: false,
      });
    } else {
      parkAtStart(nextLeadIn);
    }
    renderFrameRef.current();
  }, [
    audioUrl,
    smText,
    beginPlaybackWithLeadIn,
    bumpPlayIntent,
    clearPreRoll,
    clearSilentClock,
    parkAtStart,
    releaseAllInputs,
    stopVolumeFade,
  ]);

  // Reset scoring cleanly and reconcile mute preference when toggling Watch <-> Play Along
  useEffect(() => {
    releaseAllInputs();
    setResultsSummary(null);
    if (mode === "play") {
      applyMuted(userMutePrefRef.current ?? false);
      resetGameForSeek(gameStateRef.current, getEffectiveResetTime());
    } else if (userMutePrefRef.current === null) {
      applyMuted(true);
    }
    renderFrameRef.current();
  }, [mode, applyMuted, getEffectiveResetTime, releaseAllInputs]);

  useEffect(() => {
    const audio = audioRef.current;
    if (!audio || !Number.isFinite(audio.duration) || audio.duration <= 0) {
      setDuration(activeChart?.durationSec ?? 0);
    }
  }, [activeChart?.durationSec]);

  const pressInput = useCallback(
    (col: LaneIndex, sourceId: string) => {
      const sources = laneSourcesRef.current[col];
      if (sources.has(sourceId)) return;
      sources.add(sourceId);
      setPadVisualActive(col, true);

      const gs = gameStateRef.current;
      const nowMs = performance.now();
      if (isPlayingRef.current) {
        const tSec = peekPlaybackTimeSec(nowMs);
        const hit = pressLane(gs, col, tSec, nowMs);
        if (hit) {
          flashPadJudgment(col, hit);
        }
      } else {
        gs.pressedLanes[col] = true;
        gs.lanePressMs[col] = nowMs;
      }
      // Paint immediate visual response on the same input frame (zero rAF wait)
      renderFrameRef.current();
    },
    [flashPadJudgment, peekPlaybackTimeSec, setPadVisualActive],
  );

  const releaseInput = useCallback(
    (col: LaneIndex, sourceId: string) => {
      const sources = laneSourcesRef.current[col];
      if (!sources.delete(sourceId)) return;
      if (sources.size > 0) return;

      releaseLane(gameStateRef.current, col);
      setPadVisualActive(col, false);
      renderFrameRef.current();
    },
    [setPadVisualActive],
  );

  const mapCanvasClientXToLane = useCallback((clientX: number): LaneIndex => {
    const canvas = canvasRef.current;
    if (!canvas) return 0;
    const rect = canvas.getBoundingClientRect();
    const W = rect.width > 0 ? rect.width : 320;
    const laneW = Math.max(16, Math.min(68, (W - 64) / 4));
    const startX = (W - laneW * 4) / 2;
    const relX = clientX - rect.left;
    // Extend outer edges to canvas bounds so there are zero dead gutter zones on mobile
    if (relX < startX + laneW) return 0;
    if (relX < startX + laneW * 2) return 1;
    if (relX < startX + laneW * 3) return 2;
    return 3;
  }, []);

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

      if (e.code === "KeyM") {
        e.preventDefault();
        if (e.repeat) return;
        toggleMuteRef.current();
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
        void togglePlaybackRef.current();
        return;
      }

      if (modeRef.current !== "play") return;

      if (e.code === "KeyR") {
        e.preventDefault();
        if (e.repeat) return;
        if (document.activeElement instanceof HTMLButtonElement) {
          document.activeElement.blur();
        }
        void startFromBeginningRef.current();
        return;
      }

      const col = keyToLane(e.code);
      if (col === null) return;
      if (!isPlayingRef.current) return;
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

  // Pure single-frame renderer + cleanly cancelled playback rAF loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let cancelled = false;

    const renderFrame = () => {
      const nowMs = performance.now();
      const audio = audioRef.current;
      const tSec = flushPreRollIfDue(nowMs);
      const beatPos = timeSecToBeat(
        tSec,
        simfile.offset,
        simfile.bpms,
        simfile.stops,
      );

      if (
        modeRef.current === "play" &&
        (preRollRef.current.active || (audio && !audio.paused))
      ) {
        advanceGameTime(gameStateRef.current, tSec, nowMs);
      }

      const mediaRunning =
        silentClockRef.current.active || Boolean(audio && !audio.paused);
      if (
        !preRollRef.current.active &&
        mediaRunning &&
        Math.abs(tSec - lastUiTimeRef.current) >= 0.1
      ) {
        lastUiTimeRef.current = tSec;
        setCurrentTime(tSec);
      }

      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      const containerW = canvasContainerRef.current?.clientWidth ?? 0;
      const W = containerW > 0 ? containerW : rect.width > 0 ? rect.width : 520;
      const H = rect.height > 0 ? rect.height : 290;
      if (
        canvas.width !== Math.floor(W * dpr) ||
        canvas.height !== Math.floor(H * dpr)
      ) {
        canvas.width = Math.floor(W * dpr);
        canvas.height = Math.floor(H * dpr);
      }

      ctx.save();
      ctx.scale(dpr, dpr);
      drawChartCanvas({
        ctx,
        width: W,
        height: H,
        timeSec: tSec,
        beatPos,
        speed,
        notes: activeChart?.notes ?? [],
        mode: modeRef.current,
        gameState: modeRef.current === "play" ? gameStateRef.current : null,
        nowMs,
        isDesktopViewport: window.innerWidth >= 640,
        isPlaying: isPlayingRef.current,
      });
      ctx.restore();
    };

    renderFrameRef.current = renderFrame;

    const tick = () => {
      if (cancelled) return;
      renderFrame();
      if (isPlaying && !cancelled) {
        rafRef.current = requestAnimationFrame(tick);
      }
    };

    if (isPlaying) {
      rafRef.current = requestAnimationFrame(tick);
    } else {
      renderFrame();
    }

    let resizeRaf = 0;
    const scheduleResizeRender = () => {
      if (cancelled || resizeRaf !== 0) return;
      resizeRaf = requestAnimationFrame(() => {
        resizeRaf = 0;
        if (!cancelled) renderFrame();
      });
    };

    const ro =
      typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(() => {
            if (!cancelled) renderFrame();
          })
        : null;
    if (canvasContainerRef.current) {
      ro?.observe(canvasContainerRef.current);
    }
    ro?.observe(canvas);
    window.addEventListener("resize", scheduleResizeRender);

    return () => {
      cancelled = true;
      cancelAnimationFrame(rafRef.current);
      if (resizeRaf !== 0) {
        cancelAnimationFrame(resizeRaf);
      }
      window.removeEventListener("resize", scheduleResizeRender);
      ro?.disconnect();
    };
  }, [
    activeChart,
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
    audio.currentTime = 0;
    clockRef.current = {
      lastAudioTime: 0,
      lastPerfMs: performance.now(),
      lastReturned: 0,
      wasPlaying: false,
    };
    resetGameForSeek(gameStateRef.current, 0);
    setCurrentTime(0);
    lastUiTimeRef.current = 0;
    setResultsSummary(null);
    releaseAllInputs();
    if (
      document.activeElement instanceof HTMLInputElement &&
      document.activeElement.type === "range"
    ) {
      document.activeElement.blur();
    }
    const startMuted =
      userMutePrefRef.current ??
      (modeRef.current === "watch" ? isMutedRef.current : false);
    beginPlaybackWithLeadIn(audio, activeLeadInRef.current, intent, {
      muted: startMuted,
      fadeOnStart: false,
      autoplayFallback: modeRef.current === "watch" && startMuted,
      primeAudio: true,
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
      stopVolumeFade(true);
      const targetMuted =
        userMutePrefRef.current ??
        (modeRef.current === "watch" ? isMutedRef.current : false);
      if (preRollRef.current.atRest && preRollRef.current.remainingSec > 0.02) {
        beginPlaybackWithLeadIn(audio, preRollRef.current.remainingSec, intent, {
          muted: targetMuted,
          fadeOnStart: false,
          autoplayFallback: modeRef.current === "watch" && targetMuted,
          primeAudio: true,
        });
        return;
      }
      if (needsAudioReload(audio)) {
        audio.load();
      }
      primingIntentRef.current = 0;
      applyMuted(targetMuted);
      playPendingRef.current = true;
      try {
        await audio.play();
        if (!isMountedRef.current || playIntentRef.current !== intent) return;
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
      stopVolumeFade(true);
      if (preRollRef.current.active) {
        const curT = peekPlaybackTimeSec(performance.now());
        parkAtStart(Math.max(0, -curT), preRollRef.current.totalSec);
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
        clockRef.current = {
          lastAudioTime: curT,
          lastPerfMs: nowMs,
          lastReturned: curT,
          wasPlaying: false,
        };
        lastUiTimeRef.current = curT;
        setCurrentTime(curT);
      }
      audio.pause();
      isPlayingRef.current = false;
      setIsPlaying(false);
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

  const handleVolumeChange = (e: ChangeEvent<HTMLInputElement>) => {
    const raw = Number.parseFloat(e.target.value);
    if (!Number.isFinite(raw)) return;
    const next = Math.min(1, Math.max(0, raw));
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

  const handleSeek = (e: ChangeEvent<HTMLInputElement>) => {
    const val = Number.parseFloat(e.target.value);
    const audio = audioRef.current;
    if (audio && Number.isFinite(val)) {
      const wasInPreRoll = preRollRef.current.active;
      const wasSilent = silentClockRef.current.active;
      clearPreRoll();
      if (wasSilent) {
        startSilentClock(silentClockRef.current, val, performance.now());
      }
      if (wasInPreRoll && needsAudioReload(audio)) {
        audio.load();
      }
      seekAudioSafely(audio, val);
      clockRef.current = {
        lastAudioTime: val,
        lastPerfMs: performance.now(),
        lastReturned: val,
        wasPlaying: !audio.paused,
      };
      lastUiTimeRef.current = val;
      setCurrentTime(val);
      setResultsSummary(null);
      releaseAllInputs();
      if (mode === "play") {
        resetGameForSeek(gameStateRef.current, val);
        if (val <= 0.02 && !isPlayingRef.current && !wasInPreRoll) {
          parkAtStart(activeLeadInRef.current);
        }
      }
      if (wasInPreRoll) {
        const intent = bumpPlayIntent();
        primingIntentRef.current = 0;
        audio.volume = volumeRef.current;
        audio.muted = isMutedRef.current;
        void audio.play().catch(() => {
          if (!isMountedRef.current || playIntentRef.current !== intent) return;
          if (modeRef.current === "watch" && isMutedRef.current) {
            engageSilentWatchFallback(audio, intent, val);
            return;
          }
          isPlayingRef.current = false;
          setIsPlaying(false);
        });
      }
      renderFrameRef.current();
    }
  };

  const handleDownloadZip = async () => {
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
      const [data, resolvedBanner, resolvedBg] = await Promise.all([
        audioBlob
          ? Promise.resolve(audioBlob)
          : fetch(audioUrl).then((res) => {
              if (!res.ok) throw new Error(`Audio fetch failed (${res.status})`);
              return res.blob();
            }),
        bannerData ? Promise.resolve(bannerData) : fetchOptionalBlob(bannerUrl),
        backgroundData
          ? Promise.resolve(backgroundData)
          : fetchOptionalBlob(backgroundUrl),
      ]);
      const { zipBlob, zipFilename } = await buildStepManiaZip({
        title,
        smText,
        audioData: data,
        audioFilename,
        bannerData: resolvedBanner,
        backgroundData: resolvedBg,
        jacketData,
        jacketFilename,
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

  const totalSec = duration > 0 ? duration : (activeChart?.durationSec ?? 0);

  return (
    <div className="space-y-2.5">
      <audio
        ref={audioRef}
        src={audioUrl}
        loop={mode === "watch"}
        preload="auto"
        onLoadedMetadata={(e) => {
          e.currentTarget.volume = volumeRef.current;
          const d = e.currentTarget.duration;
          if (Number.isFinite(d) && d > 0) setDuration(d);
          flushPendingAudioSeek(e.currentTarget);
        }}
        onCanPlay={(e) => {
          flushPendingAudioSeek(e.currentTarget);
        }}
        onPlay={(e) => {
          if (primingIntentRef.current !== 0 || e.currentTarget.paused) return;
          if (silentClockRef.current.active) {
            stopSilentClock(silentClockRef.current);
            const cur = e.currentTarget.currentTime;
            clockRef.current = {
              lastAudioTime: cur,
              lastPerfMs: performance.now(),
              lastReturned: cur,
              wasPlaying: true,
            };
          }
          isPlayingRef.current = true;
          setIsPlaying(true);
          isMutedRef.current = e.currentTarget.muted;
          setIsMuted(e.currentTarget.muted);
          setResultsSummary(null);
        }}
        onPause={(e) => {
          if (
            primingIntentRef.current !== 0 ||
            preRollRef.current.active ||
            silentClockRef.current.active ||
            !e.currentTarget.paused
          ) {
            return;
          }
          isPlayingRef.current = false;
          setIsPlaying(false);
          // HTMLMediaElement fires pause right before ended; keep pressedLanes intact for finalizeGame()
          if (!e.currentTarget.ended) {
            releaseAllInputs();
          }
        }}
        onEnded={() => {
          clearPreRoll();
          clearSilentClock();
          isPlayingRef.current = false;
          setIsPlaying(false);
          if (modeRef.current === "play") {
            const audioDur =
              audioRef.current?.duration &&
              Number.isFinite(audioRef.current.duration)
                ? audioRef.current.duration
                : totalSec;
            finalizeGame(gameStateRef.current, audioDur, performance.now());
            releaseAllInputs();
            renderFrameRef.current();
            const summary = summarizeGame(gameStateRef.current);
            if (summary.judgedCount > 0) {
              setResultsSummary(summary);
            }
          } else {
            releaseAllInputs();
          }
        }}
      />

      {/* Difficulty & Speed Controls: clean 5-col equal grid on mobile (zero scrollbars/clipping) */}
      <div className="flex items-center justify-between gap-2 text-xs">
        <div className="grid grid-cols-5 w-full sm:w-auto sm:flex sm:items-center gap-1">
          {simfile.charts.map((c) => {
            const active = c.difficulty === activeChart?.difficulty;
            const style = DIFFICULTY_STYLES[c.difficulty];
            return (
              <button
                key={c.difficulty}
                type="button"
                aria-pressed={active}
                onClick={(e) => {
                  e.currentTarget.blur();
                  handleSelectDifficulty(c.difficulty);
                }}
                className={
                  active
                    ? `px-1 sm:px-2.5 py-1.5 sm:py-1 rounded-lg border ${style.active} font-semibold text-center transition cursor-pointer`
                    : `px-1 sm:px-2.5 py-1.5 sm:py-1 rounded-lg border border-[#1F293B] bg-[#0B0F18] text-[#94A3B8] ${style.hover} text-center transition cursor-pointer`
                }
              >
                <span className="sm:hidden">
                  {MOBILE_DIFF_LABELS[c.difficulty]}
                </span>
                <span className="hidden sm:inline">{c.difficulty}</span>
              </button>
            );
          })}
        </div>
        <div className="hidden sm:flex items-center gap-1.5 shrink-0">
          <span className="text-[#94A3B8]">Speed</span>
          <div
            className="inline-flex items-center rounded-lg border border-[#1F293B] bg-[#0B0F18] overflow-hidden"
            role="group"
            aria-label="Scroll speed"
          >
            <button
              type="button"
              disabled={speed <= MIN_SPEED}
              onClick={(e) => {
                if (e.detail > 0) e.currentTarget.blur();
                setSpeed((s) => clampSpeed(s - SPEED_STEP));
              }}
              aria-label="Decrease scroll speed"
              className="px-2 py-1 text-[#CBD5E1] hover:bg-[#161D2E] hover:text-[#F8FAFC] disabled:opacity-35 disabled:cursor-not-allowed transition cursor-pointer"
            >
              −
            </button>
            <span
              aria-live="polite"
              className="w-11 text-center sc-mono text-[#60A5FA] font-semibold select-none"
            >
              {formatSpeed(speed)}
            </span>
            <button
              type="button"
              disabled={speed >= MAX_SPEED}
              onClick={(e) => {
                if (e.detail > 0) e.currentTarget.blur();
                setSpeed((s) => clampSpeed(s + SPEED_STEP));
              }}
              aria-label="Increase scroll speed"
              className="px-2 py-1 text-[#CBD5E1] hover:bg-[#161D2E] hover:text-[#F8FAFC] disabled:opacity-35 disabled:cursor-not-allowed transition cursor-pointer"
            >
              +
            </button>
          </div>
        </div>
      </div>

      {/* Mode Switch Bar: Watch (Auto-preview) vs Play Along (Keyboard / Touch) */}
      <div className="flex items-center justify-between gap-2 text-xs">
        <div className="inline-flex items-center rounded-lg bg-[#090C12] p-0.5 border border-[#1F293B] shrink-0">
          <button
            type="button"
            aria-pressed={mode === "watch"}
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              if (mode !== "watch") {
                const nextMuted = userMutePrefRef.current ?? true;
                applyMuted(nextMuted);
                setMode("watch");
                if (preRollRef.current.active) {
                  preRollRef.current.autoplayFallback = true;
                }
                const audio = audioRef.current;
                if (audio && !isPlayingRef.current) {
                  const intent = bumpPlayIntent();
                  if (audio.ended) {
                    audio.currentTime = 0;
                    setCurrentTime(0);
                    lastUiTimeRef.current = 0;
                    setResultsSummary(null);
                    beginPlaybackWithLeadIn(
                      audio,
                      activeLeadInRef.current,
                      intent,
                      {
                        muted: nextMuted,
                        fadeOnStart: false,
                        autoplayFallback: true,
                        primeAudio: !nextMuted,
                      },
                    );
                  } else if (
                    preRollRef.current.atRest &&
                    preRollRef.current.remainingSec > 0.02
                  ) {
                    beginPlaybackWithLeadIn(
                      audio,
                      preRollRef.current.remainingSec,
                      intent,
                      {
                        muted: nextMuted,
                        fadeOnStart: false,
                        autoplayFallback: true,
                        primeAudio: !nextMuted,
                      },
                    );
                  } else {
                    void attemptAutoplay(audio, intent, nextMuted);
                  }
                }
              }
            }}
            className={
              mode === "watch"
                ? "px-2.5 py-1 rounded-md bg-[#2563EB] text-white font-semibold shadow-sm whitespace-nowrap cursor-pointer transition"
                : "px-2.5 py-1 rounded-md text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.05] whitespace-nowrap cursor-pointer transition"
            }
          >
            Watch
          </button>
          <button
            type="button"
            aria-pressed={mode === "play"}
            onClick={(e) => {
              e.currentTarget.blur();
              if (mode !== "play") {
                bumpPlayIntent();
                primingIntentRef.current = 0;
                stopVolumeFade(true);
                clearSilentClock();
                const audio = audioRef.current;
                if (audio) {
                  audio.pause();
                  audio.currentTime = 0;
                }
                clockRef.current = {
                  lastAudioTime: 0,
                  lastPerfMs: performance.now(),
                  lastReturned: 0,
                  wasPlaying: false,
                };
                parkAtStart(activeLeadInRef.current);
                isPlayingRef.current = false;
                setIsPlaying(false);
                setCurrentTime(0);
                lastUiTimeRef.current = 0;
                setResultsSummary(null);
                releaseAllInputs();
                resetGameForSeek(gameStateRef.current, 0);
                setMode("play");
              }
            }}
            className={
              mode === "play"
                ? "px-2.5 py-1 rounded-md bg-[#2563EB] text-white font-semibold shadow-sm whitespace-nowrap cursor-pointer transition"
                : "px-2.5 py-1 rounded-md text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.05] whitespace-nowrap cursor-pointer transition"
            }
          >
            Play Along
          </button>
        </div>

        <div className="flex items-center gap-2 min-w-0">
          {mode === "play" ? (
            currentTime > 0.25 ? (
              <button
                type="button"
                onClick={() => void startFromBeginning()}
                className="px-2 py-1 rounded-md border border-[#26334A] bg-[#0B0F18] text-[#E2E8F0] hover:border-[#3B82F6] text-[11px] font-medium shrink-0 inline-flex items-center gap-1.5 cursor-pointer"
              >
                <span>Restart</span>
                <kbd className="hidden sm:inline-block px-1 py-0.5 rounded bg-white/10 border border-white/15 text-[10px] sc-mono text-[#CBD5E1] leading-none">
                  R
                </kbd>
              </button>
            ) : (
              <span className="hidden sm:inline text-xs text-[#94A3B8] truncate">
                Hit arrows as they reach the top
              </span>
            )
          ) : (
            <span className="hidden sm:inline text-xs text-[#94A3B8] truncate">
              Auto-preview (select Play Along to play)
            </span>
          )}
        </div>
      </div>

      {/* 4-Panel Scrolling Arrow Canvas + Optional Results Overlay */}
      <div
        ref={canvasContainerRef}
        className="relative rounded-xl overflow-hidden border border-[#1F293B] bg-[#070A10]"
      >
        <div className="pointer-events-none absolute top-2.5 left-3 z-10 flex items-center gap-1.5 text-[11px] sc-mono text-[#94A3B8]">
          <span className="text-[#CBD5E1] font-medium">
            {Math.round(bpm)} BPM
          </span>
          {activeChart && (
            <>
              <span aria-hidden="true" className="text-[#475569]">
                ·
              </span>
              <span className="text-[#94A3B8]">Lv {activeChart.meter}</span>
            </>
          )}
        </div>
        <div
          className="sm:hidden absolute top-2 right-2.5 z-10 inline-flex items-center rounded-md bg-[#090C12]/90 border border-[#3B82F6]/50 text-[11px] sc-mono overflow-hidden"
          role="group"
          aria-label="Scroll speed"
        >
          <button
            type="button"
            disabled={speed <= MIN_SPEED}
            onClick={() => setSpeed((s) => clampSpeed(s - SPEED_STEP))}
            aria-label="Decrease scroll speed"
            className="min-w-[24px] min-h-[24px] px-1.5 py-0.5 text-[#CBD5E1] active:bg-[#161D2E] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer"
          >
            −
          </button>
          <span
            aria-live="polite"
            className="w-10 text-center text-[#60A5FA] font-semibold select-none"
          >
            {formatSpeed(speed)}
          </span>
          <button
            type="button"
            disabled={speed >= MAX_SPEED}
            onClick={() => setSpeed((s) => clampSpeed(s + SPEED_STEP))}
            aria-label="Increase scroll speed"
            className="min-w-[24px] min-h-[24px] px-1.5 py-0.5 text-[#CBD5E1] active:bg-[#161D2E] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer"
          >
            +
          </button>
        </div>
        <canvas
          ref={canvasRef}
          onContextMenu={(e) => {
            if (mode === "play") e.preventDefault();
          }}
          onPointerDown={(e) => {
            if (mode !== "play") return;
            if (e.pointerType === "mouse" && e.button !== 0) return;
            e.preventDefault();
            try {
              e.currentTarget.setPointerCapture(e.pointerId);
            } catch {
              // Pointer capture unavailable on synthetic events
            }
            if (e.pointerType === "touch") {
              try {
                navigator.vibrate?.(6);
              } catch {}
            }
            const col = mapCanvasClientXToLane(e.clientX);
            canvasPointersRef.current.set(e.pointerId, col);
            pressInput(col, `cvs:${e.pointerId}`);
          }}
          onPointerUp={(e) => {
            const col = canvasPointersRef.current.get(e.pointerId);
            if (col === undefined) return;
            canvasPointersRef.current.delete(e.pointerId);
            releaseInput(col, `cvs:${e.pointerId}`);
          }}
          onPointerCancel={(e) => {
            const col = canvasPointersRef.current.get(e.pointerId);
            if (col === undefined) return;
            canvasPointersRef.current.delete(e.pointerId);
            releaseInput(col, `cvs:${e.pointerId}`);
          }}
          onLostPointerCapture={(e) => {
            const col = canvasPointersRef.current.get(e.pointerId);
            if (col === undefined) return;
            canvasPointersRef.current.delete(e.pointerId);
            releaseInput(col, `cvs:${e.pointerId}`);
          }}
          className={`w-full block ${mode === "play" ? "h-[252px] sm:h-[290px] sc-touch-pad cursor-pointer" : "h-[290px]"}`}
          aria-label="4-panel scrolling dance chart studio"
        />

        {isPlaying && isMuted && mode === "watch" && (
          <button
            type="button"
            onClick={() => applyMuted(false, true)}
            className="absolute bottom-3 left-3 z-10 px-2.5 py-1 rounded-lg bg-[#090C12]/90 border border-[#3B82F6]/70 text-[#F8FAFC] hover:border-[#38BDF8] text-xs font-semibold shadow-lg cursor-pointer"
          >
            🔇 Tap for sound
          </button>
        )}

        {!isPlaying && !resultsSummary && (
          <button
            type="button"
            onClick={() => void togglePlayback()}
            aria-label={
              mode === "play" && currentTime <= 0.25
                ? "Start Play Along"
                : "Resume song"
            }
            className="absolute top-[54%] left-1/2 -translate-x-1/2 -translate-y-1/2 z-10 bg-[#0A1122]/95 backdrop-blur-md border border-[#38BDF8]/75 hover:border-[#38BDF8] hover:bg-[#111D38]/95 text-[#F8FAFC] text-xs sm:text-[13px] font-semibold px-4 py-2 rounded-full shadow-[0_8px_28px_rgba(37,99,235,0.28)] inline-flex items-center gap-2 cursor-pointer whitespace-nowrap transition"
          >
            <span
              className="text-[#38BDF8] text-[11px] leading-none"
              aria-hidden="true"
            >
              ▶
            </span>
            <span>
              {mode === "play" && currentTime <= 0.25
                ? "Start Play Along"
                : "Paused"}
            </span>
            <kbd className="hidden sm:inline-block px-1.5 py-0.5 rounded bg-white/12 border border-white/20 text-[10px] sc-mono text-[#E2E8F0] leading-none">
              Space
            </kbd>
            <span className="sm:hidden text-[#CBD5E1] font-normal">
              Tap to play
            </span>
          </button>
        )}

        {resultsSummary && mode === "play" && (
          <div className="absolute inset-0 z-20 bg-[#070A10]/90 backdrop-blur-sm flex items-center justify-center p-2.5 sm:p-4">
            <div className="w-full max-w-sm rounded-2xl bg-[#111622] border border-[#26334A] p-3 sm:p-3.5 space-y-2 sm:space-y-2.5 shadow-2xl">
              <div className="flex items-center justify-between gap-2.5">
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="text-[10px] uppercase tracking-wider text-[#94A3B8] font-semibold">
                      Song Clear
                    </span>
                    {resultsSummary.fullCombo && (
                      <span className="px-1.5 py-0.5 rounded bg-[#38BDF8]/15 border border-[#38BDF8]/45 text-[#38BDF8] text-[9px] font-bold sc-mono tracking-wide leading-none">
                        FULL COMBO
                      </span>
                    )}
                  </div>
                  <div className="text-xs sm:text-sm font-bold text-[#F8FAFC] truncate max-w-[215px]">
                    {title}
                  </div>
                  <div className="text-[11px] sm:text-xs sc-mono text-[#CBD5E1]">
                    {resultsSummary.accuracyPct.toFixed(1)}% · Max Combo{" "}
                    {resultsSummary.maxCombo}
                  </div>
                </div>
                <div
                  className={`w-10 h-10 sm:w-11 sm:h-11 rounded-xl border flex items-center justify-center text-xl sm:text-2xl font-black sc-mono shrink-0 ${GRADE_COLORS[resultsSummary.grade]}`}
                >
                  {resultsSummary.grade}
                </div>
              </div>

              <div className="grid grid-cols-5 gap-1 text-center text-[10px] sc-mono">
                <div className="rounded-lg bg-[#0B0F18] py-1 sm:py-1.5 border border-[#1F293B]">
                  <div className="text-[#38BDF8] font-bold">
                    {resultsSummary.counts.marvelous}
                  </div>
                  <div className="text-[#94A3B8]">Marv</div>
                </div>
                <div className="rounded-lg bg-[#0B0F18] py-1 sm:py-1.5 border border-[#1F293B]">
                  <div className="text-[#FACC15] font-bold">
                    {resultsSummary.counts.perfect}
                  </div>
                  <div className="text-[#94A3B8]">Perf</div>
                </div>
                <div className="rounded-lg bg-[#0B0F18] py-1 sm:py-1.5 border border-[#1F293B]">
                  <div className="text-[#10B981] font-bold">
                    {resultsSummary.counts.great}
                  </div>
                  <div className="text-[#94A3B8]">Great</div>
                </div>
                <div className="rounded-lg bg-[#0B0F18] py-1 sm:py-1.5 border border-[#1F293B]">
                  <div className="text-[#60A5FA] font-bold">
                    {resultsSummary.counts.good}
                  </div>
                  <div className="text-[#94A3B8]">Good</div>
                </div>
                <div className="rounded-lg bg-[#0B0F18] py-1 sm:py-1.5 border border-[#1F293B]">
                  <div className="text-[#FF3B5C] font-bold">
                    {resultsSummary.counts.miss}
                  </div>
                  <div className="text-[#94A3B8]">Miss</div>
                </div>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 px-2 py-1 rounded-lg bg-[#0B0F18]/80 border border-[#1F293B] text-[10px] sm:text-[11px] sc-mono text-[#94A3B8]">
                <span>
                  Early{" "}
                  <span className="text-[#38BDF8] font-semibold">
                    {resultsSummary.earlyCount}
                  </span>{" "}
                  / Late{" "}
                  <span className="text-[#F59E0B] font-semibold">
                    {resultsSummary.lateCount}
                  </span>
                </span>
                {resultsSummary.meanOffsetMs !== null && (
                  <span>
                    Offset{" "}
                    <span className="text-[#E2E8F0] font-semibold">
                      {formatSignedOffsetMs(resultsSummary.meanOffsetMs)}
                    </span>
                  </span>
                )}
                {resultsSummary.holdOkCount + resultsSummary.holdNgCount >
                  0 && (
                  <span>
                    OK{" "}
                    <span className="text-[#10B981] font-semibold">
                      {resultsSummary.holdOkCount}
                    </span>{" "}
                    / NG{" "}
                    <span className="text-[#FF3B5C] font-semibold">
                      {resultsSummary.holdNgCount}
                    </span>
                  </span>
                )}
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs">
                <button
                  type="button"
                  onClick={() => void startFromBeginning()}
                  className="btn-accent py-1.5 sm:py-2 rounded-lg font-semibold cursor-pointer"
                >
                  Play Again
                </button>
                <button
                  type="button"
                  disabled={downloading}
                  onClick={handleDownloadZip}
                  className="py-1.5 sm:py-2 rounded-lg sc-card-elev text-[#F8FAFC] hover:border-[#38BDF8] font-semibold cursor-pointer disabled:opacity-60"
                >
                  Download ZIP
                </button>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* 4-Panel Interactive Touch Hit Pads (mobile touchscreens; desktop uses arrow / D F J K keys + lane click) */}
      {mode === "play" && (
        <div
          className="sm:hidden grid grid-cols-4 gap-1.5 sc-touch-pad"
          role="group"
          aria-label="4-panel dance pads"
          onContextMenu={(e) => e.preventDefault()}
        >
          {PAD_META.map((pad) => (
            <button
              key={pad.col}
              ref={(el) => {
                padBtnRefs.current[pad.col] = el;
              }}
              type="button"
              data-active="false"
              aria-label={pad.ariaLabel}
              title={pad.title}
              onPointerDown={(e) => {
                if (e.pointerType === "mouse" && e.button !== 0) return;
                e.preventDefault();
                try {
                  e.currentTarget.setPointerCapture(e.pointerId);
                } catch {
                  // Pointer capture unavailable on synthetic events
                }
                if (e.pointerType === "touch") {
                  try {
                    navigator.vibrate?.(6);
                  } catch {}
                }
                pressInput(pad.col, `ptr:${e.pointerId}`);
              }}
              onPointerUp={(e) => {
                releaseInput(pad.col, `ptr:${e.pointerId}`);
              }}
              onPointerCancel={(e) => {
                releaseInput(pad.col, `ptr:${e.pointerId}`);
              }}
              onLostPointerCapture={(e) => {
                releaseInput(pad.col, `ptr:${e.pointerId}`);
              }}
              className="sc-touch-pad h-16 rounded-xl border border-[#26334A] border-b-2 border-b-[#192336] bg-[#0B0F18] hover:border-[#3B82F6] text-[#E2E8F0] flex items-center justify-center font-semibold cursor-pointer transition-transform duration-75 data-[active=true]:border-[#38BDF8] data-[active=true]:bg-[#38BDF8]/25 data-[active=true]:text-[#F8FAFC] data-[active=true]:font-bold data-[active=true]:shadow-[0_0_16px_rgba(56,189,248,0.32)] data-[active=true]:scale-[0.97] data-[active=true]:translate-y-[1px] data-[judge=marvelous]:border-[#38BDF8] data-[judge=marvelous]:shadow-[0_0_18px_rgba(56,189,248,0.5)] data-[judge=perfect]:border-[#FACC15] data-[judge=perfect]:shadow-[0_0_18px_rgba(250,204,21,0.45)] data-[judge=great]:border-[#10B981] data-[judge=great]:shadow-[0_0_18px_rgba(16,185,129,0.45)] data-[judge=good]:border-[#60A5FA] data-[judge=good]:shadow-[0_0_16px_rgba(96,165,250,0.42)]"
            >
              <PadArrowSvg rotateDeg={pad.rotateDeg} />
            </button>
          ))}
        </div>
      )}

      {/* Unified Player Transport Rail: Play/Pause (left) · Scrubber (center) · Volume (far right) */}
      {(() => {
        const progressPct =
          totalSec > 0
            ? Math.min(100, Math.max(0, (currentTime / totalSec) * 100))
            : 0;
        const displayedVolume = isMuted ? 0 : volume;
        const volumePct = Math.round(displayedVolume * 100);
        return (
          <div className="space-y-2 pt-0.5">
            <div className="flex items-center gap-1.5 sm:gap-2.5 px-2 sm:px-2.5 py-1.5 sm:py-2 rounded-xl bg-[#090D16] border border-white/[0.08]">
              <button
                type="button"
                onClick={(e) => {
                  if (e.detail > 0) e.currentTarget.blur();
                  void togglePlayback();
                }}
                aria-label={
                  isPlaying
                    ? "Pause song"
                    : mode === "play"
                      ? "Start Play Along"
                      : "Play song"
                }
                aria-keyshortcuts="Space"
                title={
                  isPlaying
                    ? "Pause (Space)"
                    : mode === "play"
                      ? "Start (Space)"
                      : "Play (Space)"
                }
                className="btn-accent w-8 h-8 sm:w-9 sm:h-9 rounded-lg shrink-0 inline-flex items-center justify-center cursor-pointer"
              >
                {isPlaying ? (
                  <svg
                    width="13"
                    height="13"
                    viewBox="0 0 24 24"
                    fill="currentColor"
                    aria-hidden="true"
                  >
                    <rect x="6" y="4" width="4" height="16" rx="1" />
                    <rect x="14" y="4" width="4" height="16" rx="1" />
                  </svg>
                ) : (
                  <svg
                    width="13"
                    height="13"
                    viewBox="0 0 24 24"
                    fill="currentColor"
                    aria-hidden="true"
                    className="translate-x-[1px]"
                  >
                    <polygon points="6 4 20 12 6 20 6 4" />
                  </svg>
                )}
              </button>

              <div className="flex items-center gap-1.5 sm:gap-2 flex-1 min-w-0">
                <span className="w-7 sm:w-8 text-right text-[11px] sc-mono tabular-nums text-[#CBD5E1] shrink-0">
                  {formatSec(currentTime)}
                </span>
                <input
                  type="range"
                  min={0}
                  max={Math.max(1, totalSec)}
                  step={0.05}
                  value={Math.min(currentTime, Math.max(1, totalSec))}
                  onChange={handleSeek}
                  onPointerUp={(e) => e.currentTarget.blur()}
                  aria-label="Song playback position"
                  style={{
                    background: `linear-gradient(to right, #38BDF8 0%, #38BDF8 ${progressPct}%, rgba(255,255,255,0.14) ${progressPct}%, rgba(255,255,255,0.14) 100%)`,
                  }}
                  className="flex-1 w-full min-w-0 h-1.5 rounded-lg cursor-pointer"
                />
                <span className="w-7 sm:w-8 text-left text-[11px] sc-mono tabular-nums text-[#94A3B8] shrink-0">
                  {formatSec(totalSec)}
                </span>
              </div>

              <div
                className="hidden min-[460px]:block w-px h-5 bg-white/[0.08] shrink-0"
                aria-hidden="true"
              />

              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={(e) => {
                    if (e.detail > 0) e.currentTarget.blur();
                    toggleMute();
                  }}
                  aria-label={isMuted ? "Unmute audio" : "Mute audio"}
                  aria-pressed={isMuted}
                  aria-keyshortcuts="m"
                  title={isMuted ? "Unmute audio (M)" : "Mute audio (M)"}
                  className={
                    isMuted
                      ? "w-8 h-8 rounded-lg border border-[#38BDF8]/50 bg-[#38BDF8]/12 text-[#7DD3FC] hover:text-[#F8FAFC] shrink-0 inline-flex items-center justify-center transition cursor-pointer"
                      : "w-8 h-8 rounded-lg border border-transparent text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.06] shrink-0 inline-flex items-center justify-center transition cursor-pointer"
                  }
                >
                  {displayedVolume === 0 ? (
                    <svg
                      width="16"
                      height="16"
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
                  ) : displayedVolume < 0.5 ? (
                    <svg
                      width="16"
                      height="16"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                      <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                    </svg>
                  ) : (
                    <svg
                      width="16"
                      height="16"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                    >
                      <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                      <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                      <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
                    </svg>
                  )}
                </button>
                {volumeAdjustable && (
                  <div className="hidden min-[460px]:flex items-center w-14 sm:w-16 min-w-0">
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.02}
                      value={displayedVolume}
                      onChange={handleVolumeChange}
                      onPointerUp={(e) => e.currentTarget.blur()}
                      aria-label="Audio volume"
                      aria-valuetext={`${volumePct}%`}
                      title={`Volume: ${volumePct}%`}
                      style={{
                        background: `linear-gradient(to right, #CBD5E1 0%, #CBD5E1 ${volumePct}%, rgba(255,255,255,0.14) ${volumePct}%, rgba(255,255,255,0.14) 100%)`,
                      }}
                      className="sc-volume-range w-full min-w-0 h-1 rounded-full cursor-pointer"
                    />
                  </div>
                )}
              </div>
            </div>

            <button
              type="button"
              disabled={downloading}
              onClick={handleDownloadZip}
              className={
                hideDesktopExport
                  ? "sm:hidden w-full py-2 rounded-lg sc-card-elev border-[#334155] text-[#F8FAFC] hover:border-[#38BDF8] text-xs font-semibold transition cursor-pointer disabled:opacity-60 inline-flex items-center justify-center gap-1.5 whitespace-nowrap"
                  : "w-full py-2 rounded-lg sc-card-elev border-[#334155] text-[#F8FAFC] hover:border-[#38BDF8] text-xs font-semibold transition cursor-pointer disabled:opacity-60 inline-flex items-center justify-center gap-1.5 whitespace-nowrap"
              }
            >
              <svg
                width="13"
                height="13"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="7 10 12 15 17 10" />
                <line x1="12" y1="15" x2="12" y2="3" />
              </svg>
              <span>
                {downloading ? "Packaging…" : "Download for StepMania"}
              </span>
            </button>
          </div>
        );
      })()}
    </div>
  );
}
