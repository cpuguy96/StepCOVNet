import { useCallback, useEffect, useId, useRef, useState } from "react";
import {
  configurePlaybackAudioSession,
  formatSignedOffsetMs,
} from "@chart/chartConstants";
import {
  advanceSmoothAudioClock,
  createSmoothAudioClock,
  resetSmoothAudioClock,
} from "@chart/PlaybackClock";
import { BackIcon, RestartIcon } from "./Icons";
import { useDialogFocus } from "./ChunkErrorBoundary";
import {
  CALIBRATION_BEAT_SEC,
  CALIBRATION_STEP_MS,
  CALIBRATION_TARGET_TAPS,
  computeCalibratedOffsetMs,
  computeVisualBeatPulse,
  createMetronomeWavBlob,
} from "../services/audioSyncCalibrator";
import { BACK_PRIORITY, useBackHandler } from "../services/backNavigation";
import { triggerTapHaptic } from "../services/haptics";
import {
  DEFAULT_AUDIO_OFFSET_MS,
  MAX_AUDIO_OFFSET_MS,
  MIN_AUDIO_OFFSET_MS,
  clampAudioOffsetMs,
} from "../services/settingsStore";

export function isAudioElementPlayable(
  audio: Pick<HTMLAudioElement, "paused" | "ended" | "readyState"> | null,
): boolean {
  return Boolean(audio && !audio.paused && !audio.ended && audio.readyState >= 2);
}

export interface AudioSyncModalProps {
  currentOffsetMs: number;
  hapticsEnabled: boolean;
  onSave: (nextOffsetMs: number) => void;
  onClose: () => void;
}

type CalibratorPhase = "ready" | "tapping" | "preview";

/**
 * Tap-to-Sync Audio Calibration Modal:
 * - Plays a synthesized 96 BPM click loop through `<audio>` (`HTMLAudioElement`)
 *   so Android Bluetooth A2DP latency matches real gameplay 1:1.
 * - Tapping phase is strictly audio-first (pad ripples ONLY on user tap, never
 *   flashing to the beat) so visual cues never fight delayed Bluetooth audio.
 * - Preview phase immediately shows a live beat ring synced with the measured
 *   offset plus tucked `-5 / Reset / +5` fine-tuning before saving.
 */
export function AudioSyncModal({
  currentOffsetMs,
  hapticsEnabled,
  onSave,
  onClose,
}: AudioSyncModalProps) {
  const [phase, setPhase] = useState<CalibratorPhase>("ready");
  const [tapCount, setTapCount] = useState<number>(0);
  const [tapFlash, setTapFlash] = useState<boolean>(false);
  const [draftOffsetMs, setDraftOffsetMs] = useState<number>(
    clampAudioOffsetMs(currentOffsetMs),
  );
  const [pulseLevel, setPulseLevel] = useState<number>(0);
  const [audioPlaying, setAudioPlaying] = useState<boolean>(false);
  const [audioError, setAudioError] = useState<string | null>(null);
  const [audioUnavailable, setAudioUnavailable] = useState<boolean>(false);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const audioCleanupRef = useRef<(() => void) | null>(null);
  const blobUrlRef = useRef<string | null>(null);
  const clockRef = useRef(createSmoothAudioClock());
  const tapTimesRef = useRef<number[]>([]);
  const lastTapPerfRef = useRef<number>(0);
  const tapFlashTimerRef = useRef<number | null>(null);
  const padRef = useRef<HTMLButtonElement | null>(null);
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const titleId = useId();
  useDialogFocus(true, dialogRef);
  const draftOffsetRef = useRef<number>(draftOffsetMs);
  draftOffsetRef.current = draftOffsetMs;
  const audioErrorRef = useRef<string | null>(audioError);
  audioErrorRef.current = audioError;
  const mountedRef = useRef<boolean>(true);
  const playAttemptRef = useRef<number>(0);

  const stopMetronome = useCallback(() => {
    playAttemptRef.current += 1;
    setAudioPlaying(false);
    const audio = audioRef.current;
    if (audio) {
      audio.pause();
      try {
        audio.currentTime = 0;
      } catch {
        // Ignore seek errors on uninitialized audio
      }
    }
  }, []);

  const ensureAudio = useCallback((): HTMLAudioElement | null => {
    if (typeof Audio === "undefined" || typeof URL === "undefined" || !URL.createObjectURL) {
      return null;
    }
    if (!audioRef.current) {
      const blob = createMetronomeWavBlob();
      const url = URL.createObjectURL(blob);
      blobUrlRef.current = url;
      const audio = new Audio();
      audio.loop = true;
      audio.preload = "auto";
      audio.setAttribute("playsinline", "true");
      const onPlaying = () => {
        if (mountedRef.current) {
          setAudioPlaying(true);
          setAudioError(null);
        }
      };
      const onPause = () => {
        if (mountedRef.current) {
          setAudioPlaying(false);
        }
      };
      const onError = () => {
        if (mountedRef.current) {
          setAudioPlaying(false);
          setAudioError("Could not start audio playback. Check device volume.");
        }
      };
      audio.addEventListener("playing", onPlaying);
      audio.addEventListener("pause", onPause);
      audio.addEventListener("error", onError);
      audio.src = url;
      audioCleanupRef.current = () => {
        audio.removeEventListener("playing", onPlaying);
        audio.removeEventListener("pause", onPause);
        audio.removeEventListener("error", onError);
      };
      audioRef.current = audio;
    }
    return audioRef.current;
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (tapFlashTimerRef.current !== null) {
        window.clearTimeout(tapFlashTimerRef.current);
      }
      if (audioCleanupRef.current) {
        audioCleanupRef.current();
        audioCleanupRef.current = null;
      }
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current.removeAttribute("src");
        audioRef.current.load();
        audioRef.current = null;
      }
      if (blobUrlRef.current && typeof URL !== "undefined" && URL.revokeObjectURL) {
        URL.revokeObjectURL(blobUrlRef.current);
        blobUrlRef.current = null;
      }
    };
  }, []);

  const startMetronomeInGesture = useCallback(
    (nextPhase: "tapping" | "preview") => {
      const attempt = ++playAttemptRef.current;
      setAudioError(null);
      setAudioPlaying(false);
      configurePlaybackAudioSession();
      const isFresh = !audioRef.current;
      const audio = ensureAudio();
      if (!audio) {
        setAudioUnavailable(true);
        setAudioError("Audio playback is not available on this device.");
        if (nextPhase === "preview") {
          setPhase("preview");
        }
        return;
      }
      setAudioUnavailable(false);
      if (
        !isFresh &&
        (audio.error ||
          (typeof HTMLMediaElement !== "undefined" &&
            audio.readyState === 0 &&
            audio.networkState === HTMLMediaElement.NETWORK_NO_SOURCE))
      ) {
        audio.load();
      }
      try {
        audio.currentTime = 0;
      } catch {
        // Ignore seek before metadata ready
      }
      resetSmoothAudioClock(clockRef.current, 0, performance.now(), true);
      setPhase(nextPhase);
      void audio
        .play()
        .then(() => {
          if (!mountedRef.current || playAttemptRef.current !== attempt) return;
          if (isAudioElementPlayable(audio)) {
            setAudioPlaying(true);
          }
        })
        .catch(() => {
          if (!mountedRef.current || playAttemptRef.current !== attempt) return;
          setAudioPlaying(false);
          setAudioError("Could not start audio playback. Check device volume.");
        });
    },
    [ensureAudio],
  );

  const handleStartTapping = useCallback(() => {
    tapTimesRef.current = [];
    lastTapPerfRef.current = 0;
    setTapCount(0);
    startMetronomeInGesture("tapping");
  }, [startMetronomeInGesture]);

  const handleOpenManual = useCallback(() => {
    setDraftOffsetMs(clampAudioOffsetMs(currentOffsetMs));
    startMetronomeInGesture("preview");
  }, [currentOffsetMs, startMetronomeInGesture]);

  const recordTap = useCallback(() => {
    const audio = audioRef.current;
    // Never accept pre-playback or errored 0s timestamps that would overwrite a real saved offset with 0 ms
    if (!isAudioElementPlayable(audio) || audioErrorRef.current) return;

    const nowMs = performance.now();
    // Guard against accidental double-fire (touchstart + click or bounce < 180 ms)
    if (nowMs - lastTapPerfRef.current < 180) return;
    lastTapPerfRef.current = nowMs;

    void triggerTapHaptic(hapticsEnabled);
    setTapFlash(true);
    if (tapFlashTimerRef.current !== null) {
      window.clearTimeout(tapFlashTimerRef.current);
    }
    tapFlashTimerRef.current = window.setTimeout(() => {
      tapFlashTimerRef.current = null;
      setTapFlash(false);
    }, 110);

    const smoothedSec = advanceSmoothAudioClock(
      clockRef.current,
      audio!.currentTime,
      nowMs,
      audio!.playbackRate || 1,
      false,
      true,
    );

    const nextSamples = [...tapTimesRef.current, smoothedSec];
    tapTimesRef.current = nextSamples;
    const count = nextSamples.length;
    setTapCount(count);

    if (count >= CALIBRATION_TARGET_TAPS) {
      const measured = computeCalibratedOffsetMs(nextSamples, CALIBRATION_BEAT_SEC);
      setDraftOffsetMs(measured ?? DEFAULT_AUDIO_OFFSET_MS);
      setPhase("preview");
    }
  }, [hapticsEnabled]);

  // Non-passive touchstart on the tap pad for lowest possible touch latency on Android/iOS
  useEffect(() => {
    if (phase !== "tapping") return;
    const el = padRef.current;
    if (!el) return;
    const onTouchStart = (e: TouchEvent) => {
      e.preventDefault();
      recordTap();
    };
    el.addEventListener("touchstart", onTouchStart, { passive: false });
    return () => {
      el.removeEventListener("touchstart", onTouchStart);
    };
  }, [phase, recordTap]);

  // Keep SmoothAudioClock running while active and animate synced visual ring during preview
  useEffect(() => {
    if (phase !== "tapping" && phase !== "preview") {
      setPulseLevel(0);
      return;
    }
    let rafId = 0;
    const tick = () => {
      const audio = audioRef.current;
      const nowMs = performance.now();
      if (audio) {
        const pausedOrEnded = audio.paused || audio.ended;
        const canExtrapolate = !pausedOrEnded && audio.readyState >= 2;
        const smoothed = advanceSmoothAudioClock(
          clockRef.current,
          audio.currentTime,
          nowMs,
          audio.playbackRate || 1,
          pausedOrEnded,
          canExtrapolate,
        );
        if (phase === "preview") {
          setPulseLevel(
            computeVisualBeatPulse(
              smoothed,
              draftOffsetRef.current,
              CALIBRATION_BEAT_SEC,
            ),
          );
        }
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(rafId);
  }, [phase]);

  const stepDraftOffset = (delta: number) => {
    setDraftOffsetMs((prev) => clampAudioOffsetMs(prev + delta));
  };

  const handleClose = useCallback(() => {
    stopMetronome();
    onClose();
  }, [onClose, stopMetronome]);

  // Dismiss cleanly on Android back gesture and Escape via centralized stack
  useBackHandler(BACK_PRIORITY.MODAL, () => {
    handleClose();
    return true;
  });

  const handleSave = () => {
    stopMetronome();
    onSave(draftOffsetMs);
  };

  return (
    <div
      ref={dialogRef}
      tabIndex={-1}
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      className="absolute inset-0 z-50 bg-[#06080C]/82 backdrop-blur-md flex flex-col px-4 pt-safe-top pb-[calc(var(--sc-safe-bottom)+1rem)] [@media(max-height:500px)]:pt-[calc(var(--sc-safe-top)+0.5rem)] [@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.5rem)] sc-scroll focus:outline-none"
    >
      <div className="my-auto w-full max-w-[360px] mx-auto rounded-2xl bg-[#0C1019] border border-white/[0.12] p-3.5 min-[360px]:p-4 space-y-5 [@media(max-height:500px)]:p-3 [@media(max-height:500px)]:space-y-2.5 shadow-2xl">
        {/* Top bar */}
        <div className="grid grid-cols-[1fr_auto_1fr] items-center gap-2">
          <button
            type="button"
            onClick={handleClose}
            aria-label="Back"
            className="justify-self-start min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] text-[13px] font-medium inline-flex items-center justify-center gap-1 cursor-pointer active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <BackIcon />
            <span>Back</span>
          </button>
          <h2
            id={titleId}
            className="text-center text-[15px] font-semibold text-[#F8FAFC] whitespace-nowrap"
          >
            Audio Sync
          </h2>
          <span aria-hidden="true" />
        </div>

        {phase === "ready" && (
          <div className="space-y-5 [@media(max-height:500px)]:space-y-2.5 text-center">
            <div className="space-y-1.5">
              <div className="text-[28px] font-bold sc-mono tabular-nums text-[#F8FAFC] leading-none">
                {formatSignedOffsetMs(currentOffsetMs)}
              </div>
              <p className="text-[14px] text-[#CBD5E1]">
                Tap along to 8 beats to match your headphones.
              </p>
            </div>

            <div className="space-y-2.5">
              <button
                type="button"
                onClick={handleStartTapping}
                className="btn-accent w-full h-12 rounded-xl text-[15px] font-semibold text-white cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
              >
                Start
              </button>

              <button
                type="button"
                onClick={handleOpenManual}
                className="w-full min-h-[44px] rounded-xl bg-[#0B0F18] border border-white/[0.1] text-[13px] font-medium text-[#E2E8F0] active:bg-white/[0.08] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Adjust manually
              </button>
            </div>
          </div>
        )}

        {phase === "tapping" && (
          <div className="space-y-4">
            {/* Audio-first tap pad: reacts ONLY to the user's tap so eyes never fight delayed Bluetooth audio */}
            <button
              ref={padRef}
              type="button"
              disabled={!audioPlaying || Boolean(audioError)}
              aria-busy={(!audioPlaying && !audioError) || undefined}
              onPointerDown={(e) => {
                if (e.pointerType === "touch" || !e.isPrimary || e.button !== 0) {
                  return;
                }
                recordTap();
              }}
              onClick={(e) => {
                // Support keyboard (Enter/Space) & Switch Access without double-firing touch/mouse pointerdown
                if (e.detail === 0) recordTap();
              }}
              className={`w-full min-h-[168px] [@media(max-height:500px)]:min-h-[112px] rounded-2xl border flex flex-col items-center justify-center gap-2 select-none sc-touch-pad cursor-pointer disabled:opacity-55 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                tapFlash
                  ? "bg-[#38BDF8]/18 border-[#38BDF8]/70 scale-[0.985]"
                  : "bg-[#070A10] border-white/[0.14] active:bg-[#38BDF8]/15"
              }`}
            >
              <span className="text-[18px] font-semibold text-[#F8FAFC]">
                {audioPlaying && !audioError
                  ? "Tap to the beat"
                  : audioError
                    ? "Audio paused"
                    : "Starting audio…"}
              </span>
              <span className="text-[13px] sc-mono tabular-nums text-[#94A3B8]">
                {tapCount} / {CALIBRATION_TARGET_TAPS}
              </span>
            </button>
            <span
              className="sr-only"
              role="status"
              aria-live="polite"
              aria-atomic="true"
            >
              {audioError
                ? ""
                : audioPlaying
                  ? `${tapCount} of ${CALIBRATION_TARGET_TAPS} beats`
                  : "Starting audio…"}
            </span>

            {/* 8 progress dots */}
            <div
              aria-hidden="true"
              className="flex items-center justify-center gap-2 py-1"
            >
              {Array.from({ length: CALIBRATION_TARGET_TAPS }, (_, idx) => {
                const filled = idx < tapCount;
                return (
                  <span
                    key={idx}
                    className={`w-2.5 h-2.5 rounded-full transition ${
                      filled
                        ? "bg-[#38BDF8] scale-110"
                        : "bg-white/[0.12]"
                    }`}
                  />
                );
              })}
            </div>
          </div>
        )}

        {phase === "preview" && (
          <div className="space-y-4 [@media(max-height:500px)]:space-y-2.5">
            {/* Live synced visual beat ring locked to draftOffsetMs */}
            <div className="flex flex-col items-center justify-center py-3 space-y-2.5 [@media(max-height:500px)]:py-1 [@media(max-height:500px)]:space-y-1.5">
              <div className="relative w-20 h-20 [@media(max-height:500px)]:w-14 [@media(max-height:500px)]:h-14 flex items-center justify-center">
                <div
                  aria-hidden="true"
                  className="absolute inset-0 rounded-full border-2 border-[#38BDF8]"
                  style={{
                    transform: `scale(${0.76 + pulseLevel * 0.34})`,
                    opacity: 0.24 + pulseLevel * 0.76,
                  }}
                />
                <div
                  aria-hidden="true"
                  className="w-10 h-10 [@media(max-height:500px)]:w-7 [@media(max-height:500px)]:h-7 rounded-full bg-[#38BDF8]"
                  style={{
                    transform: `scale(${0.78 + pulseLevel * 0.28})`,
                    opacity: 0.22 + pulseLevel * 0.78,
                  }}
                />
              </div>
              <div
                role="status"
                aria-live="polite"
                aria-atomic="true"
                className="text-[26px] [@media(max-height:500px)]:text-[22px] font-bold sc-mono tabular-nums text-[#F8FAFC] leading-none"
              >
                {formatSignedOffsetMs(draftOffsetMs)}
              </div>
            </div>

            {/* Optional fine-tune stepper tucked cleanly inside calibration modal */}
            <div className="flex items-center justify-between gap-2 pt-3 [@media(max-height:500px)]:pt-2 border-t border-white/[0.08]">
              <button
                type="button"
                aria-label="Reset audio sync"
                disabled={draftOffsetMs === DEFAULT_AUDIO_OFFSET_MS}
                onClick={() => setDraftOffsetMs(DEFAULT_AUDIO_OFFSET_MS)}
                className="min-h-[44px] px-3 rounded-xl bg-[#0B0F18] border border-white/[0.1] text-[13px] font-medium text-[#E2E8F0] cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Reset
              </button>
              <div
                role="group"
                aria-label="Audio sync"
                className="w-[164px] min-[360px]:w-[180px] shrink-0 grid grid-cols-[44px_1fr_44px] items-center rounded-xl border border-white/[0.1] bg-[#06080C] overflow-hidden"
              >
                <button
                  type="button"
                  aria-label="Decrease audio sync (−5)"
                  disabled={draftOffsetMs <= MIN_AUDIO_OFFSET_MS}
                  onClick={() => stepDraftOffset(-CALIBRATION_STEP_MS)}
                  className="h-11 rounded-l-xl inline-flex items-center justify-center text-[14px] font-semibold sc-mono text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                >
                  −5
                </button>
                <span
                  aria-hidden="true"
                  className="text-center text-[13px] font-semibold sc-mono tabular-nums text-[#F8FAFC]"
                >
                  {formatSignedOffsetMs(draftOffsetMs)}
                </span>
                <button
                  type="button"
                  aria-label="Increase audio sync (+5)"
                  disabled={draftOffsetMs >= MAX_AUDIO_OFFSET_MS}
                  onClick={() => stepDraftOffset(CALIBRATION_STEP_MS)}
                  className="h-11 rounded-r-xl inline-flex items-center justify-center text-[14px] font-semibold sc-mono text-[#CBD5E1] hover:bg-white/[0.06] disabled:opacity-35 disabled:cursor-not-allowed cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                >
                  +5
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5 pt-1 [@media(max-height:500px)]:pt-0">
              <button
                type="button"
                onClick={handleStartTapping}
                className="min-h-[48px] [@media(max-height:500px)]:min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] text-[14px] font-semibold text-[#F8FAFC] inline-flex items-center justify-center gap-1.5 cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <RestartIcon />
                <span>Try again</span>
              </button>
              <button
                type="button"
                onClick={handleSave}
                className="btn-accent min-h-[48px] [@media(max-height:500px)]:min-h-[44px] rounded-xl text-[15px] font-semibold text-white cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
              >
                Save
              </button>
            </div>
          </div>
        )}

        {audioError && (
          <div className="rounded-xl border border-[#FF3B5C]/45 bg-[#FF3B5C]/10 px-3 py-2.5 text-[13px] text-[#FECDD3] flex items-center justify-between gap-3">
            <span role="alert">{audioError}</span>
            {!audioUnavailable && (
              <button
                type="button"
                onClick={() => {
                  if (phase === "preview") {
                    startMetronomeInGesture("preview");
                  } else {
                    handleStartTapping();
                  }
                }}
                className="shrink-0 min-h-[44px] px-3 rounded-lg bg-[#0B0F18] border border-white/[0.14] text-[13px] font-semibold text-[#F8FAFC] cursor-pointer active:bg-white/[0.08] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Retry
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
