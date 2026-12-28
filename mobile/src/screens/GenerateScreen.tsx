import { formatSec } from "@chart/chartConstants";
import type { PickedAudioFile } from "../services/audioPick";
import { formatBytes } from "../services/audioValidate";
import type { PendingJobRecord } from "../types/song";

export type GeneratePhase = "idle" | "picking" | "uploading" | "generating";

export interface GenerateScreenProps {
  phase: GeneratePhase;
  selectedAudio: PickedAudioFile | null;
  elapsedSec: number;
  statusHint: string;
  errorMsg: string | null;
  pendingJob: PendingJobRecord | null;
  onPickAudio: () => void;
  onStartGenerate: () => void;
  onClearSelected: () => void;
  onResumePending: () => void;
  onDiscardPending: () => void;
}

export function GenerateScreen({
  phase,
  selectedAudio,
  elapsedSec,
  statusHint,
  errorMsg,
  pendingJob,
  onPickAudio,
  onStartGenerate,
  onClearSelected,
  onResumePending,
  onDiscardPending,
}: GenerateScreenProps) {
  const busy = phase === "uploading" || phase === "generating";

  return (
    <div className="px-4 pt-safe-top pb-6 max-w-lg mx-auto space-y-5">
      <header className="pt-1">
        <h1 className="text-[20px] font-bold tracking-tight text-[#F8FAFC] leading-tight">
          Generate Chart
        </h1>
        <p className="text-[13px] text-[#94A3B8] mt-0.5">
          Create a 4-panel chart from your own audio file and save it offline.
        </p>
      </header>

      {/* Pending-job auto-resume banner */}
      {pendingJob && !busy && (
        <section
          role="status"
          className="rounded-2xl border border-[#38BDF8]/45 bg-[#0B1426] p-4 space-y-3"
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
              className="min-h-[44px] px-3.5 rounded-xl border border-white/[0.14] bg-white/[0.04] text-[13px] font-medium text-[#CBD5E1] cursor-pointer"
            >
              Dismiss
            </button>
          </div>
        </section>
      )}

      {/* Main picker / selected file card */}
      <section className="rounded-2xl bg-[#0C1019] border border-white/[0.09] p-4 space-y-4">
        {!selectedAudio && !busy && (
          <div className="space-y-4 text-center py-3">
            <div className="w-12 h-12 mx-auto rounded-2xl bg-[#131927] border border-white/[0.1] flex items-center justify-center text-[#38BDF8]">
              <svg
                width="24"
                height="24"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M9 18V5l12-2v13" />
                <circle cx="6" cy="18" r="3" />
                <circle cx="18" cy="16" r="3" />
              </svg>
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

        {selectedAudio && (
          <div className="space-y-3">
            <div className="rounded-xl bg-[#080B13] border border-white/[0.08] p-3.5 space-y-2">
              <div className="text-[15px] font-semibold text-[#F8FAFC] break-words">
                {selectedAudio.title}
              </div>
              <div className="text-[12px] text-[#94A3B8] truncate">
                {selectedAudio.filename}
              </div>
              <div className="flex flex-wrap items-center gap-3 text-[12px] sc-mono tabular-nums text-[#CBD5E1] pt-1">
                <span className="text-[#34D399]">Format OK</span>
                <span>{formatBytes(selectedAudio.sizeBytes)}</span>
                {selectedAudio.durationSec > 0 && (
                  <span>{formatSec(selectedAudio.durationSec)}</span>
                )}
              </div>
            </div>

            {!busy && (
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={onStartGenerate}
                  className="btn-accent flex-1 min-h-[48px] px-4 rounded-xl text-[15px] font-semibold cursor-pointer"
                >
                  Generate Chart
                </button>
                <button
                  type="button"
                  onClick={onClearSelected}
                  className="min-h-[48px] px-4 rounded-xl border border-white/[0.14] bg-[#131927] text-[14px] font-medium text-[#E2E8F0] cursor-pointer"
                >
                  Change
                </button>
              </div>
            )}
          </div>
        )}

        {/* Active generation progress */}
        {busy && (
          <div className="space-y-3 pt-1" role="status" aria-live="polite">
            <div className="flex items-center justify-between text-[13px]">
              <span className="font-semibold text-[#F8FAFC]">
                {phase === "uploading" ? "Uploading audio..." : "Generating chart..."}
              </span>
              <span className="sc-mono tabular-nums text-[#7DD3FC]">
                {formatSec(elapsedSec)}
              </span>
            </div>
            <div
              role="progressbar"
              aria-label="Chart generation in progress"
              className="h-1.5 w-full rounded-full bg-white/[0.1] overflow-hidden"
            >
              <div className="h-full w-2/3 rounded-full bg-[#38BDF8] animate-pulse" />
            </div>
            <p className="text-[13px] text-[#94A3B8] leading-relaxed">
              {statusHint}
            </p>
            <p className="text-[12px] text-[#94A3B8]">
              Screen stays awake while generating. If you switch apps, your job resumes automatically when you return.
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

      {/* User-owned audio & privacy notice */}
      <section className="rounded-2xl bg-[#0C1019]/70 border border-white/[0.07] p-4 space-y-2 text-[13px] text-[#94A3B8] leading-relaxed">
        <p className="text-[#CBD5E1] font-medium">
          Your audio stays private
        </p>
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
