import { useEffect, useId, useRef, useState } from "react";
import { formatSec } from "@chart/chartConstants";
import { AudioPreviewCard } from "../components/AudioPreviewCard";
import {
  CheckIcon,
  CloseIcon,
  ImageIcon,
  MusicNoteIcon,
} from "../components/Icons";
import {
  isFilePickerCanceledError,
  pickCoverImage,
  type PickedAudioFile,
  type PickedCoverImage,
} from "../services/audioPick";
import { toFriendlyMobileError } from "../services/userError";
import {
  clampPreviewTime,
  createPreviewAudioController,
  resolvePreviewAudioErrorMessage,
  stepPreviewTime,
  type PreviewAudioController,
  type PreviewPlaybackState,
} from "../services/previewAudio";
import type { PendingJobRecord } from "../types/song";

export {
  clampPreviewTime,
  resolvePreviewAudioErrorMessage,
  stepPreviewTime,
  type PreviewPlaybackState,
};

export type GeneratePhase =
  | "idle"
  | "picking"
  | "uploading"
  | "generating"
  | "saving";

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

const AUDIO_FORMAT_PILLS = ["MP3", "M4A", "WAV", "FLAC", "OGG"] as const;

const PIPELINE_STAGES = [
  "Uploading audio",
  "Creating charts",
  "Saving to Library",
] as const;

export function resolvePipelineState(phase: GeneratePhase): {
  activeIndex: number;
  indeterminate: boolean;
} {
  if (phase === "uploading") {
    return { activeIndex: 0, indeterminate: true };
  }
  if (phase === "saving") {
    return { activeIndex: 2, indeterminate: false };
  }
  return { activeIndex: 1, indeterminate: true };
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
  const busy =
    phase === "uploading" || phase === "generating" || phase === "saving";

  const titleInputId = useId();
  const artistInputId = useId();

  // Managed preview Audio controller & blob URL (cleanly revoked on clear/unmount)
  const previewCtrlRef = useRef<PreviewAudioController | null>(null);
  const [previewState, setPreviewState] = useState<PreviewPlaybackState>("idle");
  const [previewTime, setPreviewTime] = useState<number>(0);
  const [previewDuration, setPreviewDuration] = useState<number>(0);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [coverError, setCoverError] = useState<string | null>(null);
  const [pickingCover, setPickingCover] = useState<boolean>(false);

  useEffect(() => {
    setPreviewState("idle");
    setPreviewTime(0);
    setPreviewDuration(selectedAudio?.durationSec ?? 0);
    setPreviewError(null);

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
    const audio = new Audio();
    const controller = createPreviewAudioController(audio, url, {
      initialDurationSec: selectedAudio.durationSec,
      onStateChange: setPreviewState,
      onTimeChange: setPreviewTime,
      onDurationChange: setPreviewDuration,
      onError: setPreviewError,
    });
    previewCtrlRef.current = controller;

    return () => {
      controller.destroy();
      previewCtrlRef.current = null;
      URL.revokeObjectURL(url);
    };
  }, [busy, selectedAudio]);

  const stopPreviewNow = () => {
    previewCtrlRef.current?.stop();
  };

  const handleTogglePreview = () => {
    previewCtrlRef.current?.toggle();
  };

  const handleSeekPreview = (nextSec: number) => {
    previewCtrlRef.current?.seek(nextSec);
  };

  const handleStepPreview = (deltaSec: number) => {
    previewCtrlRef.current?.step(deltaSec);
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
      if (isFilePickerCanceledError(err)) return;
      setCoverError(
        toFriendlyMobileError(
          err,
          "Could not read that image. Please choose another image.",
        ),
      );
    } finally {
      setPickingCover(false);
    }
  };

  const pipeline = resolvePipelineState(phase);
  const effectiveHint =
    phase === "generating" && elapsedSec >= 25
      ? "Taking a moment to start up…"
      : statusHint;

  return (
    <div className="min-h-full px-4 pt-3 pb-6 [@media(max-height:500px)]:pt-2 [@media(max-height:500px)]:pb-2.5 max-w-lg mx-auto flex flex-col justify-between gap-5 [@media(max-height:500px)]:gap-2">
      <div className="space-y-5 [@media(max-height:500px)]:space-y-2 flex-1 flex flex-col">
        <header className="pt-1 [@media(max-height:500px)]:pt-0 shrink-0">
          <h1 className="text-[22px] [@media(max-height:500px)]:text-[18px] font-semibold tracking-tight text-[#F8FAFC] leading-tight">
            Add Song
          </h1>
        </header>

        {/* Pending-job auto-resume banner */}
        {pendingJob && !busy && (
          <section
            aria-label="Pending chart"
            className="rounded-2xl border border-[#38BDF8]/40 bg-[#0B1426] p-4 space-y-3 shrink-0"
          >
            <div role="status" aria-live="polite" aria-atomic="true">
              <h2 className="text-[14px] font-semibold text-[#F8FAFC]">
                Chart ready to resume
              </h2>
              <p className="text-[13px] text-[#CBD5E1] mt-0.5 truncate">
                {pendingJob.title}
              </p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onResumePending}
                className="btn-accent flex-1 min-h-[44px] px-4 rounded-xl text-[14px] font-semibold cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0B1426]"
              >
                Resume
              </button>
              <button
                type="button"
                onClick={onDiscardPending}
                className="min-h-[44px] px-3.5 rounded-xl border border-white/[0.12] bg-white/[0.04] text-[13px] font-medium text-[#CBD5E1] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Dismiss
              </button>
            </div>
          </section>
        )}

        {/* Main studio card (vertically centered when idle so thumb zone stays balanced) */}
        <div
          className={!selectedAudio && !busy ? "my-auto space-y-4" : "space-y-4"}
        >
          <section
            aria-label="Song setup"
            className="rounded-2xl bg-[#0B0F17] border border-white/[0.08] p-5 [@media(max-height:500px)]:p-3 space-y-4 [@media(max-height:500px)]:space-y-2.5"
          >
            {!selectedAudio && !busy && (
              <div className="space-y-5 [@media(max-height:500px)]:space-y-2.5 text-center py-3 [@media(max-height:500px)]:py-0.5">
                <div className="w-14 h-14 [@media(max-height:500px)]:w-9 [@media(max-height:500px)]:h-9 [@media(max-height:500px)]:rounded-xl mx-auto rounded-2xl bg-[#131927] border border-white/[0.12] flex items-center justify-center text-[#CBD5E1]">
                  <MusicNoteIcon />
                </div>
                <div className="space-y-2.5 [@media(max-height:500px)]:space-y-1.5">
                  <h2 className="text-[17px] font-semibold text-[#F8FAFC] tracking-tight">
                    Choose an audio file
                  </h2>
                  <ul
                    className="flex flex-wrap items-center justify-center gap-1.5 list-none m-0 p-0"
                    aria-label="Supported audio formats"
                  >
                    {AUDIO_FORMAT_PILLS.map((fmt) => (
                      <li
                        key={fmt}
                        className="px-2 py-0.5 rounded-md border border-white/[0.08] bg-[#06080C]/85 text-[12px] sc-mono text-[#CBD5E1]"
                      >
                        {fmt}
                      </li>
                    ))}
                  </ul>
                  <p className="text-[12px] sc-mono text-[#94A3B8]">
                    Up to 25 MB · 6 min
                  </p>
                </div>
                <button
                  type="button"
                  onClick={onPickAudio}
                  className="btn-accent w-full min-h-[48px] [@media(max-height:500px)]:min-h-[44px] px-5 rounded-xl text-[15px] font-semibold cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0B0F17]"
                >
                  Select Audio File
                </button>
              </div>
            )}

            {selectedAudio && !busy && (
              <form
                noValidate
                onSubmit={(e) => {
                  e.preventDefault();
                  if (customTitle.trim().length === 0) return;
                  stopPreviewNow();
                  onStartGenerate();
                }}
                className="space-y-4"
              >
                <AudioPreviewCard
                  filename={selectedAudio.filename}
                  sizeBytes={selectedAudio.sizeBytes}
                  previewState={previewState}
                  previewTime={previewTime}
                  previewDuration={previewDuration}
                  fallbackDurationSec={selectedAudio.durationSec}
                  previewError={previewError}
                  onTogglePreview={handleTogglePreview}
                  onSeekPreview={handleSeekPreview}
                  onStepPreview={handleStepPreview}
                />

                {/* Song Title & Artist inputs (16px avoids WebView auto-zoom) */}
                <div className="space-y-3">
                  <div className="space-y-1.5">
                    <label
                      htmlFor={titleInputId}
                      className="block text-[13px] font-medium text-[#CBD5E1]"
                    >
                      Song Title
                    </label>
                    <input
                      id={titleInputId}
                      type="text"
                      required
                      aria-required="true"
                      value={customTitle}
                      maxLength={80}
                      onChange={(e) => onChangeTitle(e.target.value)}
                      placeholder="Enter song title"
                      className="w-full min-h-[48px] px-3.5 rounded-xl bg-[#070A10] border border-white/[0.12] text-[16px] text-[#F8FAFC] placeholder:text-[#94A3B8]/80 focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    />
                  </div>

                  <div className="space-y-1.5">
                    <label
                      htmlFor={artistInputId}
                      className="block text-[13px] font-medium text-[#CBD5E1]"
                    >
                      Artist (optional)
                    </label>
                    <input
                      id={artistInputId}
                      type="text"
                      value={customArtist}
                      maxLength={80}
                      onChange={(e) => onChangeArtist(e.target.value)}
                      placeholder="Artist or subtitle"
                      className="w-full min-h-[48px] px-3.5 rounded-xl bg-[#070A10] border border-white/[0.12] text-[16px] text-[#F8FAFC] placeholder:text-[#94A3B8]/80 focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    />
                  </div>
                </div>

                {/* Cover art picker tile */}
                <div className="flex items-center gap-2.5 rounded-xl bg-[#070A10] border border-white/[0.08] p-2.5">
                  <button
                    type="button"
                    disabled={pickingCover}
                    aria-busy={pickingCover || undefined}
                    onClick={() => void handlePickCover()}
                    aria-label={
                      customCover
                        ? `${customCover.filename}, custom cover: change image`
                        : "Cover art, default: choose custom cover image"
                    }
                    className="min-w-0 flex-1 rounded-lg flex items-center gap-3 text-left cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    <div className="w-14 h-14 rounded-lg overflow-hidden bg-[#131927] border border-white/[0.1] shrink-0 flex items-center justify-center text-[#CBD5E1]">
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
                    <div className="min-w-0 flex-1 space-y-0.5">
                      <div className="text-[13px] font-medium text-[#F8FAFC] truncate">
                        {customCover ? customCover.filename : "Cover art"}
                      </div>
                      <div className="text-[12px] text-[#94A3B8] truncate">
                        {customCover ? "Custom cover" : "Default"}
                      </div>
                    </div>
                  </button>
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      disabled={pickingCover}
                      aria-busy={pickingCover || undefined}
                      aria-label={
                        pickingCover
                          ? "Opening… cover image"
                          : customCover
                            ? "Change cover image"
                            : "Choose cover image"
                      }
                      onClick={() => void handlePickCover()}
                      className="min-h-[44px] px-3 rounded-lg bg-[#131927] border border-white/[0.12] text-[13px] font-medium text-[#E2E8F0] cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      {pickingCover
                        ? "Opening…"
                        : customCover
                          ? "Change"
                          : "Choose"}
                    </button>
                    {customCover && (
                      <button
                        type="button"
                        disabled={pickingCover}
                        onClick={() => onChangeCover(null)}
                        aria-label="Remove custom cover"
                        className="w-11 h-11 rounded-lg bg-[#131927] border border-white/[0.12] text-[#94A3B8] inline-flex items-center justify-center cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
                    type="submit"
                    disabled={customTitle.trim().length === 0}
                    className="btn-accent flex-1 min-h-[48px] px-4 rounded-xl text-[15px] font-semibold cursor-pointer disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0B0F17]"
                  >
                    Generate Chart
                  </button>
                  <button
                    type="button"
                    aria-label="Change audio file"
                    onClick={() => {
                      stopPreviewNow();
                      onClearSelected();
                    }}
                    className="min-h-[48px] px-4 rounded-xl border border-white/[0.12] bg-[#131927] text-[14px] font-medium text-[#E2E8F0] cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    Change
                  </button>
                </div>
              </form>
            )}

            {/* Honest 3-step live pipeline (no fake timer checkmarks or stalled percentages) */}
            {busy && (
              <div className="space-y-4 pt-1">
                <div className="space-y-4" aria-busy="true">
                  <div className="flex items-center justify-between gap-2 text-[14px]">
                    <span className="font-semibold text-[#F8FAFC] truncate">
                      {customTitle.trim() ||
                        selectedAudio?.title ||
                        pendingJob?.title ||
                        "Generating chart"}
                    </span>
                    <span className="shrink-0 sc-mono tabular-nums text-[#7DD3FC] text-[13px]">
                      {formatSec(elapsedSec)}
                    </span>
                  </div>

                  <div
                    role="progressbar"
                    aria-label="Chart generation in progress"
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuetext={
                      pipeline.indeterminate
                        ? PIPELINE_STAGES[pipeline.activeIndex]
                        : `100%, ${PIPELINE_STAGES[pipeline.activeIndex]}`
                    }
                    {...(pipeline.indeterminate ? {} : { "aria-valuenow": 100 })}
                    className="relative h-1.5 w-full rounded-full bg-white/[0.1] overflow-hidden"
                  >
                    {pipeline.indeterminate ? (
                      <div className="sc-progress-indeterminate absolute inset-y-0 left-0 w-2/5 rounded-full bg-gradient-to-r from-[#2563EB] via-[#38BDF8] to-[#7DD3FC]" />
                    ) : (
                      <div className="h-full w-full rounded-full bg-[#34D399] transition-[width] duration-300 ease-out" />
                    )}
                  </div>

                  <ol className="space-y-2.5 pt-1">
                    {PIPELINE_STAGES.map((label, idx) => {
                      const done = idx < pipeline.activeIndex;
                      const active = idx === pipeline.activeIndex;
                      return (
                        <li
                          key={label}
                          aria-current={active ? "step" : undefined}
                          className={`flex items-center gap-3 text-[13px] ${
                            done
                              ? "text-[#34D399]"
                              : active
                                ? "text-[#F8FAFC] font-medium"
                                : "text-[#94A3B8]"
                          }`}
                        >
                          <span
                            aria-hidden="true"
                            className={`w-6 h-6 rounded-full border flex items-center justify-center shrink-0 text-[12px] sc-mono tabular-nums ${
                              done
                                ? "bg-[#10B981]/15 border-[#10B981]/50 text-[#34D399]"
                                : active
                                  ? "bg-[#38BDF8]/15 border-[#38BDF8]/60 text-[#7DD3FC]"
                                  : "bg-white/[0.03] border-white/[0.1] text-[#94A3B8]"
                            }`}
                          >
                            {done ? <CheckIcon /> : idx + 1}
                          </span>
                          <span>{label}</span>
                          {done && (
                            <span className="sr-only"> (completed)</span>
                          )}
                        </li>
                      );
                    })}
                  </ol>
                </div>

                <p className="text-[12px] text-[#94A3B8] leading-relaxed">
                  <span role="status" aria-live="polite" aria-atomic="true">
                    {effectiveHint}
                  </span>{" "}
                  Safe to switch apps while this runs.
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
        </div>
      </div>

      <p className="text-[12px] text-[#94A3B8] text-center px-2 shrink-0">
        We never save your audio.
      </p>
    </div>
  );
}
