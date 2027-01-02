import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { formatDurationSec, withTokenQuery } from "../api";

export const WAVEFORM_BAR_COUNT = 72;

interface CachedWaveform {
  peaks: number[];
  duration: number;
}

const PEAK_CACHE = new Map<string, CachedWaveform>();
const MAX_PEAK_CACHE = 32;

function rememberWaveform(key: string, entry: CachedWaveform): void {
  if (!key) return;
  if (PEAK_CACHE.has(key)) {
    PEAK_CACHE.delete(key);
  }
  PEAK_CACHE.set(key, entry);
  while (PEAK_CACHE.size > MAX_PEAK_CACHE) {
    const oldest = PEAK_CACHE.keys().next().value;
    if (oldest !== undefined) PEAK_CACHE.delete(oldest);
    else break;
  }
}

export function buildSyntheticPeaks(seedText: string, count = WAVEFORM_BAR_COUNT): number[] {
  let hash = 2166136261;
  for (let i = 0; i < seedText.length; i++) {
    hash ^= seedText.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const bars: number[] = [];
  for (let i = 0; i < count; i++) {
    hash ^= i * 31;
    hash = Math.imul(hash, 16777619);
    const norm = ((hash >>> 0) % 1000) / 1000;
    const envelope = Math.sin((i / Math.max(1, count - 1)) * Math.PI);
    bars.push(Math.max(0.14, Math.min(1, 0.22 + envelope * 0.45 + norm * 0.38)));
  }
  return bars;
}

export function downsampleAudioPeaks(
  channelData: Float32Array,
  count = WAVEFORM_BAR_COUNT,
): number[] {
  if (channelData.length === 0 || count <= 0) return [];
  const blockSize = Math.max(1, Math.floor(channelData.length / count));
  const raw: number[] = [];
  let maxPeak = 0;
  for (let i = 0; i < count; i++) {
    const start = i * blockSize;
    const end = Math.min(channelData.length, start + blockSize);
    let peak = 0;
    // Stride large blocks for snappy decoding without blocking UI thread
    const step = Math.max(1, Math.floor((end - start) / 256));
    for (let j = start; j < end; j += step) {
      const amp = Math.abs(channelData[j]);
      if (amp > peak) peak = amp;
    }
    raw.push(peak);
    if (peak > maxPeak) maxPeak = peak;
  }
  const scale = maxPeak > 1e-4 ? maxPeak : 1;
  return raw.map((v) => Math.max(0.12, Math.min(1, v / scale)));
}

export interface WaveformPlayerProps {
  audioUrl: string;
  titleSeed: string;
  durationHintSec?: number;
  sweepProgress?: number | null;
  progressLabel?: string;
  compact?: boolean;
}

export function WaveformPlayer({
  audioUrl,
  titleSeed,
  durationHintSec = 0,
  sweepProgress = null,
  progressLabel,
  compact = false,
}: WaveformPlayerProps) {
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const scrubbingPointerIdRef = useRef<number | null>(null);
  const playAttemptRef = useRef<number>(0);
  const authedUrl = useMemo(() => withTokenQuery(audioUrl), [audioUrl]);
  const cachedInit = authedUrl ? PEAK_CACHE.get(authedUrl) : undefined;
  const [peaks, setPeaks] = useState<number[]>(() =>
    cachedInit ? cachedInit.peaks : buildSyntheticPeaks(titleSeed),
  );
  const [isPlaying, setIsPlaying] = useState(false);
  const [playError, setPlayError] = useState<string | null>(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(
    cachedInit && cachedInit.duration > 0 ? cachedInit.duration : durationHintSec,
  );

  useEffect(() => {
    playAttemptRef.current += 1;
    setIsPlaying(false);
    setPlayError(null);
    setCurrentTime(0);
    scrubbingPointerIdRef.current = null;

    const cached = authedUrl ? PEAK_CACHE.get(authedUrl) : undefined;
    if (cached) {
      setPeaks(cached.peaks);
      setDuration(cached.duration > 0 ? cached.duration : durationHintSec);
      return;
    }

    setDuration(durationHintSec);
    setPeaks(buildSyntheticPeaks(titleSeed));

    if (!authedUrl || typeof window === "undefined") return;
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;

    const ac = new AbortController();
    let ctx: AudioContext | null = null;
    let cancelled = false;

    const run = async () => {
      try {
        const res = await fetch(authedUrl, { signal: ac.signal });
        if (!res.ok) return;
        const buf = await res.arrayBuffer();
        if (cancelled) return;
        ctx = new AudioCtx();
        const decoded = await ctx.decodeAudioData(buf.slice(0));
        if (cancelled) return;
        const channel = decoded.getChannelData(0);
        const computed = downsampleAudioPeaks(channel, WAVEFORM_BAR_COUNT);
        if (computed.length > 0) {
          const resolvedDur =
            Number.isFinite(decoded.duration) && decoded.duration > 0
              ? decoded.duration
              : durationHintSec;
          rememberWaveform(authedUrl, { peaks: computed, duration: resolvedDur });
          setPeaks(computed);
          if (resolvedDur > 0) {
            setDuration(resolvedDur);
          }
        }
      } catch {
        // Keep deterministic synthetic waveform if decoding fails or aborts
      } finally {
        if (ctx && ctx.state !== "closed") {
          void ctx.close().catch(() => {});
        }
      }
    };

    void run();
    return () => {
      playAttemptRef.current += 1;
      cancelled = true;
      ac.abort();
      if (ctx && ctx.state !== "closed") {
        void ctx.close().catch(() => {});
      }
    };
  }, [authedUrl, titleSeed, durationHintSec]);

  const isSweep = sweepProgress !== null;

  useEffect(() => {
    const audioEl = audioRef.current;
    if (isSweep) {
      playAttemptRef.current += 1;
      scrubbingPointerIdRef.current = null;
      setIsPlaying(false);
      setPlayError(null);
      setCurrentTime(0);
    }
    return () => {
      audioEl?.pause();
    };
  }, [isSweep, authedUrl]);

  const effectiveProgress =
    sweepProgress !== null
      ? Math.max(0, Math.min(1, sweepProgress))
      : duration > 0
        ? Math.max(0, Math.min(1, currentTime / duration))
        : 0;

  const seekToClientX = (clientX: number) => {
    if (sweepProgress !== null) return;
    const el = trackRef.current;
    const audio = audioRef.current;
    if (!el || !audio) return;
    const rect = el.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
    const targetDur = Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : duration;
    if (targetDur <= 0) return;
    const nextSec = frac * targetDur;
    try {
      audio.currentTime = nextSec;
      setCurrentTime(
        Number.isFinite(audio.currentTime) ? audio.currentTime : nextSec,
      );
    } catch {
      // Ignore pre-metadata seeks
    }
  };

  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (sweepProgress !== null || scrubbingPointerIdRef.current !== null) return;
    if (e.pointerType === "mouse" && e.button !== 0) return;
    scrubbingPointerIdRef.current = e.pointerId;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic events without active pointer capture
    }
    seekToClientX(e.clientX);
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (sweepProgress !== null || scrubbingPointerIdRef.current !== e.pointerId) {
      return;
    }
    seekToClientX(e.clientX);
  };

  const handlePointerUpOrCancel = (e: PointerEvent<HTMLDivElement>) => {
    if (scrubbingPointerIdRef.current !== e.pointerId) return;
    scrubbingPointerIdRef.current = null;
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore release failures on unmounted or synthetic targets
    }
  };

  const togglePlay = () => {
    const audio = audioRef.current;
    if (!audio || !authedUrl || sweepProgress !== null) return;
    if (audio.paused) {
      const attempt = ++playAttemptRef.current;
      setPlayError(null);
      void audio.play().catch((err: unknown) => {
        if (playAttemptRef.current !== attempt) return;
        const name = (err as { name?: unknown } | null)?.name;
        if (name === "AbortError") return;
        setIsPlaying(false);
        setPlayError(
          "Preview unavailable for this audio format. You can still generate a chart.",
        );
      });
    } else {
      playAttemptRef.current += 1;
      audio.pause();
    }
  };

  const progressPct = Math.round(effectiveProgress * 100);
  const playheadIdx = Math.round(effectiveProgress * Math.max(0, peaks.length - 1));

  return (
    <div className={`rounded-xl bg-[#090D16] border border-white/[0.08] ${compact ? "p-3" : "p-4"}`}>
      {!isSweep && authedUrl && (
        <audio
          ref={audioRef}
          src={authedUrl}
          preload="metadata"
          onLoadedMetadata={(e) => {
            const d = e.currentTarget.duration;
            if (Number.isFinite(d) && d > 0) setDuration(d);
          }}
          onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
          onPlay={() => {
            setPlayError(null);
            setIsPlaying(true);
          }}
          onPause={() => setIsPlaying(false)}
          onEnded={() => setIsPlaying(false)}
          onError={() => {
            setIsPlaying(false);
            setPlayError(
              "Preview unavailable for this audio format. You can still generate a chart.",
            );
          }}
        />
      )}
      <div className="flex items-center gap-3">
        {!isSweep && (
          <button
            type="button"
            disabled={!authedUrl}
            onClick={togglePlay}
            aria-label={isPlaying ? "Pause preview" : "Play preview"}
            className="w-9 h-9 rounded-lg border border-white/[0.14] bg-[#1E293B] hover:border-white/[0.24] hover:bg-[#273449] text-[#F8FAFC] shrink-0 inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            {isPlaying ? (
              <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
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
        )}

        <div
          ref={trackRef}
          role={isSweep ? "progressbar" : "slider"}
          aria-label={isSweep ? "Chart generation progress" : "Audio waveform scrubber"}
          aria-valuemin={0}
          aria-valuemax={isSweep ? 100 : Math.round(duration)}
          aria-valuenow={isSweep ? progressPct : Math.round(currentTime)}
          aria-valuetext={
            isSweep
              ? progressLabel
                ? `${progressPct}% · ${progressLabel}`
                : `${progressPct}%`
              : duration > 0
                ? `${formatDurationSec(currentTime)} of ${formatDurationSec(duration)}`
                : `${formatDurationSec(currentTime)} (unknown duration)`
          }
          tabIndex={isSweep ? undefined : 0}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUpOrCancel}
          onPointerCancel={handlePointerUpOrCancel}
          onLostPointerCapture={handlePointerUpOrCancel}
          onKeyDown={(e) => {
            if (isSweep) return;
            const audio = audioRef.current;
            if (!audio) return;
            const targetDur =
              Number.isFinite(audio.duration) && audio.duration > 0
                ? audio.duration
                : duration;
            if (targetDur <= 0) return;
            let nextSec: number | null = null;
            if (e.key === "ArrowRight") {
              nextSec = Math.min(targetDur, audio.currentTime + 5);
            } else if (e.key === "ArrowLeft") {
              nextSec = Math.max(0, audio.currentTime - 5);
            } else if (e.key === "Home") {
              nextSec = 0;
            } else if (e.key === "End") {
              nextSec = targetDur;
            }
            if (nextSec !== null) {
              e.preventDefault();
              try {
                audio.currentTime = nextSec;
                setCurrentTime(
                  Number.isFinite(audio.currentTime) ? audio.currentTime : nextSec,
                );
              } catch {
                // Ignore pre-metadata seeks
              }
            }
          }}
          className={`flex-1 min-w-0 flex items-center gap-[2px] rounded-lg ${compact ? "h-11" : "h-16"} ${isSweep ? "" : "cursor-pointer touch-none"} focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 select-none`}
        >
          {peaks.map((peak, idx) => {
            const barPos = idx / Math.max(1, peaks.length - 1);
            const active = barPos <= effectiveProgress;
            const isPlayhead = idx === playheadIdx && (effectiveProgress > 0 || isSweep);
            return (
              <div
                key={idx}
                className="flex-1 min-w-0 h-full flex items-center"
              >
                <div
                  className="w-full rounded-full transition-colors duration-100"
                  style={{
                    height: `${Math.round(peak * 92)}%`,
                    backgroundColor: isPlayhead
                      ? "#F8FAFC"
                      : active
                        ? "#38BDF8"
                        : "rgba(148, 163, 184, 0.24)",
                  }}
                />
              </div>
            );
          })}
        </div>

        {!isSweep && (
          <div className="shrink-0 text-right sc-mono text-xs text-[#94A3B8] tabular-nums w-[76px]">
            <span className="text-[#F8FAFC]">{formatDurationSec(currentTime)}</span>
            <span className="text-[#94A3B8]/80"> / </span>
            <span>{formatDurationSec(duration)}</span>
          </div>
        )}
      </div>
      {!isSweep && playError && (
        <p role="alert" className="mt-2 text-xs text-[#FF8FA3]">
          {playError}
        </p>
      )}
    </div>
  );
}
