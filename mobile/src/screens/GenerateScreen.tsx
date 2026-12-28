import { useEffect, useRef, useState } from "react";
import { formatSec } from "@chart/chartConstants";
import {
  CheckIcon,
  CloseIcon,
  ImageIcon,
  MusicNoteIcon,
  PauseIcon,
  PlayIcon,
} from "../components/Icons";
import {
  pickCoverImage,
  type PickedAudioFile,
  type PickedCoverImage,
} from "../services/audioPick";
import { formatBytes } from "../services/audioValidate";
import type { PendingJobRecord } from "../types/song";

export type GeneratePhase = "idle" | "picking" | "uploading" | "generating";

export interface GenerateScreenProps {
  phase: GeneratePhase;
  selectedAudio: PickedAudioFile | null;
  customTitle: string;
  customArtist: string;
  customCover: PickedCoverImage | null;
  elapsedSec: number;
  statusHint: string;
  errorMsg: string | null;
  pendingJob: PendingJobRecord | null;
  onChangeTitle: (value: string) => void;
  onChangeArtist: (value: string) => void;
  onChangeCover: (cover: PickedCoverImage | null) => void;
  onPickAudio: () => void;
  onStartGenerate: () => void;
  onClearSelected: () => void;
  onResumePending: () => void;
  onDiscardPending: () => void;
}

const PIPELINE_STAGES = [
  "Uploading audio",
  "Beat & stem analysis",
  "Generating 5 charts & jacket",
  "Saving offline",
] as const;

function computePipelineProgress(
  phase: GeneratePhase,
  elapsedSec: number,
): { activeIndex: number; pct: number } {
  if (phase === "uploading") {
    return { activeIndex: 0, pct: Math.min(22, 10 + elapsedSec * 3) };
  }
  if (elapsedSec < 8) {
    return { activeIndex: 1, pct: Math.min(48, 25 + elapsedSec * 2.8) };
  }
  if (elapsedSec < 22) {
    return { activeIndex: 2, pct: Math.min(82, 48 + (elapsedSec - 8) * 2.4) };
  }
  return {
    activeIndex: 3,
    pct: Math.min(94, 82 + (elapsedSec - 22) * 0.6),
  };
}

export function GenerateScreen({
  phase,
  selectedAudio,
  customTitle,
  customArtist,
  customCover,
  elapsedSec,
  statusHint,
  errorMsg,
  pendingJob,
  onChangeTitle,
  onChangeArtist,
  onChangeCover,
  onPickAudio,
  onStartGenerate,
  onClearSelected,
  onResumePending,
  onDiscardPending,
}: GenerateScreenProps) {
  const busy = phase === "uploading" || phase === "generating";

  // Managed preview Audio element & blob URL (cleanly revoked on clear/unmount)
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const [previewPlaying, setPreviewPlaying] = useState<boolean>(false);
  const [previewTime, setPreviewTime] = useState<number>(0);
  const [previewDuration, setPreviewDuration] = useState<number>(0);
  const [coverError, setCoverError] = useState<string | null>(null);
  const [pickingCover, setPickingCover] = useState<boolean>(false);

  useEffect(() => {
    setPreviewPlaying(false);
    setPreviewTime(0);
    setPreviewDuration(selectedAudio?.durationSec ?? 0);

    if (
      !selectedAudio ||
      busy ||
      typeof window === "undefined" ||
      typeof Audio === "undefined" ||
      typeof URL === "undefined" ||
      !URL.createObjectURL
    ) {
      return;
    }

    const url = URL.createObjectURL(selectedAudio.blob);
    const audio = new Audio(url);
    audio.preload = "metadata";
    audioRef.current = audio;

    const onLoaded = () => {
      if (Number.isFinite(audio.duration) && audio.duration > 0) {
        setPreviewDuration(audio.duration);
      }
    };
    const onTimeUpdate = () => {
      if (Number.isFinite(audio.currentTime)) {
        setPreviewTime(audio.currentTime);
      }
    };
    const onEnded = () => {
      setPreviewPlaying(false);
      setPreviewTime(0);
    };
    const onPause = () => setPreviewPlaying(false);
    const onPlay = () => setPreviewPlaying(true);

    audio.addEventListener("loadedmetadata", onLoaded);
    audio.addEventListener("timeupdate", onTimeUpdate);
    audio.addEventListener("ended", onEnded);
    audio.addEventListener("pause", onPause);
    audio.addEventListener("play", onPlay);

    return () => {
      audio.pause();
      audio.removeEventListener("loadedmetadata", onLoaded);
      audio.removeEventListener("timeupdate", onTimeUpdate);
      audio.removeEventListener("ended", onEnded);
      audio.removeEventListener("pause", onPause);
      audio.removeEventListener("play", onPlay);
      audio.src = "";
      audioRef.current = null;
      URL.revokeObjectURL(url);
    };
  }, [busy, selectedAudio]);

  const handleTogglePreview = () => {
    const audio = audioRef.current;
    if (!audio) return;
    if (audio.paused) {
      void audio.play().catch(() => setPreviewPlaying(false));
    } else {
      audio.pause();
    }
  };

  const handleSeekPreview = (nextSec: number) => {
    setPreviewTime(nextSec);
    const audio = audioRef.current;
    if (!audio) return;
    try {
      audio.currentTime = nextSec;
    } catch {
      // Ignore seek before metadata is loaded
    }
  };

  const handlePickCover = async () => {
    setCoverError(null);
    setPickingCover(true);
    try {
      const picked = await pickCoverImage();
      if (picked) {
        onChangeCover(picked);
      }
    } catch (err) {
      setCoverError(
        err instanceof Error ? err.message : "Could not read selected image.",
      );
    } finally {
      setPickingCover(false);
    }
  };

  const pipeline = computePipelineProgress(phase, elapsedSec);
  const safeDuration = Math.max(
    previewDuration,
    selectedAudio?.durationSec ?? 0,
    1,
  );

  return (
    <div className="px-4 pt-safe-top pb-6 max-w-lg mx-auto space-y-5">
      <header className="pt-1">
        <h1 className="text-[22px] font-semibold tracking-tight text-[#F8FAFC] leading-tight">
          Add Song
        </h1>
        <p className="text-[13px] text-[#94A3B8] mt-1">
          Preview your audio, customize details, and generate 5 playable charts saved offline.
        </p>
      </header>

      {/* Pending-job auto-resume banner */}
      {pendingJob && !busy && (
        <section
          role="status"
          className="rounded-2xl border border-[#38BDF8]/40 bg-[#0B1426] p-4 space-y-3"
        >
          <div>
            <h2 className="text-[14px] font-semibold text-[#F8FAFC]">
              Unfinished chart ready to resume
            </h2>
            <p className="text-[13px] text-[#CBD5E1] mt-0.5 truncate">
              {pendingJob.title}
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onResumePending}
              className="btn-accent flex-1 min-h-[44px] px-4 rounded-xl text-[14px] font-semibold cursor-pointer"
            >
              Resume Check
            </button>
            <button
              type="button"
              onClick={onDiscardPending}
              className="min-h-[44px] px-3.5 rounded-xl border border-white/[0.12] bg-white/[0.04] text-[13px] font-medium text-[#CBD5E1] cursor-pointer"
            >
              Dismiss
            </button>
          </div>
        </section>
      )}

      {/* Main studio card */}
      <section className="rounded-2xl bg-[#0B0F17] border border-white/[0.08] p-4 space-y-4">
        {!selectedAudio && !busy && (
          <div className="space-y-4 text-center py-4">
            <div className="w-12 h-12 mx-auto rounded-2xl bg-[#131927] border border-white/[0.1] flex items-center justify-center text-[#38BDF8]">
              <MusicNoteIcon />
            </div>
            <div className="space-y-1">
              <h2 className="text-[16px] font-semibold text-[#F8FAFC]">
                Choose an audio file
              </h2>
              <p className="text-[13px] text-[#94A3B8]">
                MP3, M4A, WAV, FLAC, or OGG. Up to 25 MB and 6 minutes.
              </p>
            </div>
            <button
              type="button"
              onClick={onPickAudio}
              className="btn-accent w-full min-h-[48px] px-5 rounded-xl text-[15px] font-semibold cursor-pointer"
            >
              Select Audio File
            </button>
          </div>
        )}

        {selectedAudio && !busy && (
          <div className="space-y-4">
            {/* Inline audio preview player */}
            <div className="rounded-xl bg-[#070A10] border border-white/[0.08] p-3 space-y-2.5">
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  onClick={handleTogglePreview}
                  aria-label={previewPlaying ? "Pause audio preview" : "Play audio preview"}
                  className="w-11 h-11 rounded-full bg-[#2563EB]/25 border border-[#38BDF8]/50 text-[#F8FAFC] inline-flex items-center justify-center shrink-0 cursor-pointer active:scale-95 transition"
                >
                  {previewPlaying ? <PauseIcon /> : <PlayIcon />}
                </button>
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="text-[13px] font-medium text-[#F8FAFC] truncate">
                    {selectedAudio.filename}
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={safeDuration}
                    step={0.1}
                    value={Math.min(previewTime, safeDuration)}
                    aria-label="Preview audio position"
                    onChange={(e) => handleSeekPreview(Number(e.target.value))}
                    className="w-full"
                  />
                </div>
              </div>

              <div className="flex items-center justify-between text-[12px] sc-mono tabular-nums text-[#94A3B8] px-0.5">
                <span>
                  {formatSec(previewTime)} / {formatSec(safeDuration)}
                </span>
                <span className="text-[#34D399] font-sans font-medium">
                  Ready ({formatBytes(selectedAudio.sizeBytes)})
                </span>
              </div>
            </div>

            {/* Song Title & Artist inputs (16px avoids WebView auto-zoom) */}
            <div className="space-y-3">
              <div className="space-y-1.5">
                <label
                  htmlFor="sc-gen-title"
                  className="block text-[13px] font-medium text-[#CBD5E1]"
                >
                  Song Title
                </label>
                <input
                  id="sc-gen-title"
                  type="text"
                  value={customTitle}
                  maxLength={80}
                  onChange={(e) => onChangeTitle(e.target.value)}
                  placeholder="Enter song title"
                  className="w-full min-h-[48px] px-3.5 rounded-xl bg-[#070A10] border border-white/[0.12] text-[16px] text-[#F8FAFC] placeholder:text-[#64748B]"
                />
              </div>

              <div className="space-y-1.5">
                <label
                  htmlFor="sc-gen-artist"
                  className="block text-[13px] font-medium text-[#CBD5E1]"
                >
                  Artist (optional)
                </label>
                <input
                  id="sc-gen-artist"
                  type="text"
                  value={customArtist}
                  maxLength={80}
                  onChange={(e) => onChangeArtist(e.target.value)}
                  placeholder="Artist or subtitle"
                  className="w-full min-h-[48px] px-3.5 rounded-xl bg-[#070A10] border border-white/[0.12] text-[16px] text-[#F8FAFC] placeholder:text-[#64748B]"
                />
              </div>
            </div>

            {/* Cover art picker tile */}
            <div className="flex items-center gap-3 rounded-xl bg-[#070A10] border border-white/[0.08] p-2.5">
              <div className="w-16 h-16 rounded-lg overflow-hidden bg-[#131927] border border-white/[0.1] shrink-0 flex items-center justify-center text-[#38BDF8]">
                {customCover?.previewUrl ? (
                  <img
                    src={customCover.previewUrl}
                    alt=""
                    className="w-full h-full object-cover"
                  />
                ) : (
                  <ImageIcon />
                )}
              </div>
              <div className="min-w-0 flex-1 space-y-1">
                <div className="text-[13px] font-medium text-[#F8FAFC] truncate">
                  {customCover
                    ? customCover.filename
                    : "Auto-generated 512×512 jacket"}
                </div>
                <div className="text-[12px] text-[#94A3B8]">
                  {customCover
                    ? "Custom cover selected"
                    : "Tap to use your own cover photo"}
                </div>
              </div>
              <div className="flex items-center gap-1 shrink-0">
                <button
                  type="button"
                  disabled={pickingCover}
                  onClick={() => void handlePickCover()}
                  className="min-h-[44px] px-3 rounded-lg bg-[#131927] border border-white/[0.12] text-[13px] font-medium text-[#E2E8F0] cursor-pointer disabled:opacity-50"
                >
                  {pickingCover ? "..." : customCover ? "Change" : "Choose"}
                </button>
                {customCover && (
                  <button
                    type="button"
                    onClick={() => onChangeCover(null)}
                    aria-label="Remove custom cover"
                    className="w-11 h-11 rounded-lg bg-[#131927] border border-white/[0.12] text-[#94A3B8] inline-flex items-center justify-center cursor-pointer"
                  >
                    <CloseIcon />
                  </button>
                )}
              </div>
            </div>

            {coverError && (
              <div
                role="alert"
                className="rounded-xl border border-[#FF3B5C]/45 bg-[#FF3B5C]/10 px-3 py-2 text-[13px] text-[#FECDD3]"
              >
                {coverError}
              </div>
            )}

            <div className="flex items-center gap-2 pt-1">
              <button
                type="button"
                onClick={onStartGenerate}
                disabled={customTitle.trim().length === 0}
                className="btn-accent flex-1 min-h-[48px] px-4 rounded-xl text-[15px] font-semibold cursor-pointer"
              >
                Generate Chart
              </button>
              <button
                type="button"
                onClick={onClearSelected}
                className="min-h-[48px] px-4 rounded-xl border border-white/[0.12] bg-[#131927] text-[14px] font-medium text-[#E2E8F0] cursor-pointer"
              >
                Change
              </button>
            </div>
          </div>
        )}

        {/* Active 4-stage generation pipeline with ONE continuous progress bar */}
        {busy && (
          <div className="space-y-4 pt-1" role="status" aria-live="polite">
            <div className="flex items-center justify-between gap-2 text-[14px]">
              <span className="font-semibold text-[#F8FAFC] truncate">
                {customTitle.trim() || selectedAudio?.title || pendingJob?.title || "Generating chart"}
              </span>
              <span className="shrink-0 sc-mono tabular-nums text-[#7DD3FC] text-[13px]">
                {formatSec(elapsedSec)}
              </span>
            </div>

            <div
              role="progressbar"
              aria-label="Chart generation progress"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={Math.round(pipeline.pct)}
              className="h-1.5 w-full rounded-full bg-white/[0.1] overflow-hidden"
            >
              <div
                className="h-full rounded-full bg-[#38BDF8] transition-[width] duration-700 ease-out"
                style={{ width: `${pipeline.pct}%` }}
              />
            </div>

            <ol className="space-y-2.5 pt-1">
              {PIPELINE_STAGES.map((label, idx) => {
                const done = idx < pipeline.activeIndex;
                const active = idx === pipeline.activeIndex;
                return (
                  <li
                    key={label}
                    className={`flex items-center gap-3 text-[13px] ${
                      done
                        ? "text-[#34D399]"
                        : active
                          ? "text-[#F8FAFC] font-medium"
                          : "text-[#64748B]"
                    }`}
                  >
                    <span
                      className={`w-6 h-6 rounded-full border flex items-center justify-center shrink-0 text-[11px] sc-mono tabular-nums ${
                        done
                          ? "bg-[#10B981]/15 border-[#10B981]/50 text-[#34D399]"
                          : active
                            ? "bg-[#38BDF8]/15 border-[#38BDF8]/60 text-[#7DD3FC]"
                            : "bg-white/[0.03] border-white/[0.1] text-[#64748B]"
                      }`}
                    >
                      {done ? <CheckIcon /> : idx + 1}
                    </span>
                    <span>{label}</span>
                  </li>
                );
              })}
            </ol>

            <p className="text-[12px] text-[#94A3B8] leading-relaxed">
              {statusHint} Screen stays awake while generating and resumes automatically if you switch apps.
            </p>
          </div>
        )}
      </section>

      {errorMsg && (
        <div
          role="alert"
          className="rounded-2xl border border-[#FF3B5C]/45 bg-[#FF3B5C]/10 p-4 text-[13px] text-[#FECDD3] leading-relaxed"
        >
          {errorMsg}
        </div>
      )}

      {/* Privacy notice */}
      <section className="rounded-2xl bg-[#0B0F17]/70 border border-white/[0.07] p-4 space-y-2 text-[13px] text-[#94A3B8] leading-relaxed">
        <p className="text-[#CBD5E1] font-medium">Your audio stays private</p>
        <p>
          Only upload audio files you own or have permission to use. Uploaded audio is processed ephemerally to generate your chart and is not stored on our servers.
        </p>
        <p>
          No storage permission is required. Android&apos;s system picker shares only the single file you select.
        </p>
      </section>
    </div>
  );
}
