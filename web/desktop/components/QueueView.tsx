import { useId, useState } from "react";
import type { ChartPayload, QueueItem, QueueSnapshot, RunMode } from "../types";

export interface QueueViewProps {
  queue: QueueSnapshot;
  packName: string;
  outputDir: string;
  runMode?: RunMode;
  offlineEngineInstalled?: boolean;
  onEnableOfflineMode?: () => void;
  onPackNameChange: (name: string) => void;
  onPickOutputDir: () => void;
  onOutputDirChange: (dir: string) => void;
  onAddFiles: () => void;
  onAddFolder: () => void;
  onStart: () => void;
  onPause: () => void;
  onResume: () => void;
  onCancel: () => void;
  onRetryItem: (itemId: string) => void;
  onRemoveItem: (itemId: string) => void;
  onClear: () => void;
  onOpenChart: (chart: ChartPayload) => void;
  onDropPaths: (files: FileList) => void;
}

const AUDIO_FORMAT_PILLS = ["MP3", "WAV", "OGG", "FLAC", "M4A"] as const;

const STATUS_STYLE: Record<QueueItem["status"], string> = {
  queued: "text-[#94A3B8] border-white/[0.1] bg-white/[0.03]",
  running: "text-[#7DD3FC] border-[#38BDF8]/45 bg-[#38BDF8]/12",
  done: "text-[#34D399] border-[#10B981]/45 bg-[#10B981]/10",
  error: "text-[#FF8FA3] border-[#FF3B5C]/45 bg-[#FF3B5C]/10",
  cancelled: "text-[#FBBF24] border-[#F59E0B]/40 bg-[#F59E0B]/10",
};

export function QueueView({
  queue,
  packName,
  outputDir,
  runMode = "offline",
  offlineEngineInstalled = true,
  onEnableOfflineMode,
  onPackNameChange,
  onPickOutputDir,
  onOutputDirChange,
  onAddFiles,
  onAddFolder,
  onStart,
  onPause,
  onResume,
  onCancel,
  onRetryItem,
  onRemoveItem,
  onClear,
  onOpenChart,
  onDropPaths,
}: QueueViewProps) {
  const outputDirId = useId();
  const requiredHintId = useId();
  const packSetupHeadingId = useId();
  const trackQueueHeadingId = useId();
  const [dragOver, setDragOver] = useState(false);
  const outputMissing = outputDir.trim().length === 0;
  const offlineBlocked = !offlineEngineInstalled || runMode === "online";
  const isRunning = queue.status === "running" || queue.status === "paused";
  const queuedCount = queue.items.filter((it) => it.status === "queued").length;
  const doneCount = queue.items.filter((it) => it.status === "done").length;
  const errorCount = queue.items.filter((it) => it.status === "error").length;
  const cancelledCount = queue.items.filter((it) => it.status === "cancelled").length;
  const hasQueued = queuedCount > 0;
  const canStart = hasQueued && !outputMissing && !isRunning && !offlineBlocked;

  const outputRequiredNow =
    outputMissing && hasQueued && !offlineBlocked && !isRunning;

  return (
    <div
      role="tabpanel"
      id="workspace-panel-queue"
      aria-labelledby="workspace-tab-queue"
      className="flex-1 min-h-0 flex flex-col overflow-hidden"
    >
    <main
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget.contains(e.relatedTarget as Node | null)) return;
        setDragOver(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        if (e.dataTransfer.files.length > 0) {
          onDropPaths(e.dataTransfer.files);
        }
      }}
      className={`flex-1 min-h-0 flex flex-col p-4 lg:p-6 overflow-hidden ${
        dragOver ? "ring-2 ring-inset ring-[#38BDF8]/60 bg-[#38BDF8]/[0.03]" : ""
      }`}
    >
      <div className="flex-1 min-h-0 w-full max-w-5xl mx-auto flex flex-col gap-4">
      <h1 className="sr-only">Batch Queue</h1>
      {offlineBlocked && (
        <div className="rounded-2xl border border-[#38BDF8]/35 bg-[#0A1120] px-4 py-3 flex flex-wrap items-center justify-between gap-3 shrink-0">
          <div className="min-w-0 space-y-0.5">
            <div className="text-xs font-semibold text-[#F8FAFC]">
              {!offlineEngineInstalled
                ? "Batch packs require the Offline AI engine"
                : "Batch Queue runs in Offline mode"}
            </div>
            <div className="text-xs text-[#94A3B8]">
              {!offlineEngineInstalled
                ? "Download the offline engine and a model in Models to build multi-song packs on this PC."
                : "Switch from Online mode to Offline mode to build multi-song packs on this PC with no upload limits."}
            </div>
          </div>
          {onEnableOfflineMode && (
            <button
              type="button"
              onClick={onEnableOfflineMode}
              className="btn-accent h-8 px-3.5 rounded-lg text-xs font-semibold shrink-0 cursor-pointer inline-flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0A1120]"
            >
              {!offlineEngineInstalled
                ? "Install Offline Engine"
                : "Switch to Offline"}
            </button>
          )}
        </div>
      )}

      {/* Step 1: Pack Destination Setup */}
      <section
        aria-labelledby={packSetupHeadingId}
        className="rounded-2xl border border-white/[0.08] bg-[#0C1019] p-4 grid grid-cols-1 md:grid-cols-12 gap-3.5 items-end shrink-0"
      >
        <h2 id={packSetupHeadingId} className="sr-only">
          Pack destination
        </h2>
        <label className="flex flex-col gap-1.5 min-w-0 md:col-span-5">
          <span className="text-xs font-medium text-[#94A3B8]">Pack Name</span>
          <input
            type="text"
            value={packName}
            onChange={(e) => onPackNameChange(e.target.value)}
            placeholder="My Pack"
            className="w-full min-w-0 h-8 px-3 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs text-[#F8FAFC] placeholder:text-[#94A3B8]/80 focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          />
        </label>

        <div className="flex flex-col gap-1.5 min-w-0 md:col-span-7">
          <div className="flex items-center justify-between gap-2">
            <label
              htmlFor={outputDirId}
              className="text-xs font-medium text-[#94A3B8]"
            >
              Output Folder
            </label>
            {outputRequiredNow && (
              <span
                id={requiredHintId}
                className="text-xs sc-mono text-[#FBBF24]"
              >
                Required
              </span>
            )}
          </div>
          <div className="flex items-center gap-2">
            <input
              id={outputDirId}
              type="text"
              value={outputDir}
              onChange={(e) => onOutputDirChange(e.target.value)}
              placeholder="Choose destination folder…"
              aria-describedby={outputRequiredNow ? requiredHintId : undefined}
              aria-invalid={outputRequiredNow || undefined}
              title={outputDir || undefined}
              className={`flex-1 min-w-0 h-8 px-2.5 rounded-lg border text-xs sc-mono bg-[#06080C] text-[#E2E8F0] placeholder:text-[#94A3B8]/80 focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                outputRequiredNow ? "border-[#F59E0B]/45" : "border-white/[0.12]"
              }`}
            />
            <button
              type="button"
              aria-label="Browse output folder"
              onClick={onPickOutputDir}
              className="h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.26] text-xs font-medium text-[#F8FAFC] shrink-0 cursor-pointer inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              Browse
            </button>
          </div>
        </div>
      </section>

      {/* Step 2: Track Queue Workspace */}
      <section
        aria-labelledby={trackQueueHeadingId}
        className="flex-1 min-h-0 flex flex-col rounded-2xl border border-white/[0.08] bg-[#0C1019]/75 overflow-hidden"
      >
        <div className="px-4 py-2.5 border-b border-white/[0.07] bg-white/[0.015] flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <h2
              id={trackQueueHeadingId}
              className="text-xs font-semibold text-[#E2E8F0]"
            >
              Track Queue
            </h2>
            {queue.items.length > 0 && (
              <span className="px-2 py-0.5 rounded-md border border-white/[0.1] bg-[#06080C]/80 text-xs sc-mono text-[#94A3B8] tabular-nums">
                {isRunning
                  ? `${doneCount}/${queue.items.length} done`
                  : `${queue.items.length} ${queue.items.length === 1 ? "track" : "tracks"}`}
              </span>
            )}
          </div>

          {queue.items.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={onAddFiles}
                className="h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.26] text-xs font-medium text-[#F8FAFC] cursor-pointer whitespace-nowrap inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                + Add Files
              </button>
              <button
                type="button"
                onClick={onAddFolder}
                className="h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.26] text-xs font-medium text-[#F8FAFC] cursor-pointer whitespace-nowrap inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                + Add Folder
              </button>
              {!isRunning && (
                <button
                  type="button"
                  aria-label="Clear track queue"
                  onClick={onClear}
                  className="h-8 px-2.5 rounded-lg text-xs text-[#94A3B8] hover:text-white cursor-pointer whitespace-nowrap inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  Clear
                </button>
              )}
            </div>
          )}
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto sc-scroll flex flex-col">
          {queue.items.length === 0 ? (
            <div className="my-auto w-full py-10 px-6 flex flex-col items-center justify-center gap-4 text-center">
              <div className="w-12 h-12 rounded-2xl bg-[#131927] border border-white/[0.1] flex items-center justify-center text-[#CBD5E1]">
                <svg
                  width="22"
                  height="22"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  aria-hidden="true"
                >
                  <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" />
                  <line x1="12" y1="11" x2="12" y2="17" />
                  <line x1="9" y1="14" x2="15" y2="14" />
                </svg>
              </div>
              <div className="space-y-2">
                <div className="sc-display text-base font-semibold text-[#F8FAFC]">
                  Drop tracks
                </div>
                <ul
                  className="flex flex-wrap items-center justify-center gap-1.5 list-none m-0 p-0"
                  aria-label="Supported audio formats"
                >
                  {AUDIO_FORMAT_PILLS.map((fmt) => (
                    <li
                      key={fmt}
                      className="px-2 py-0.5 rounded-md border border-white/[0.08] bg-[#06080C]/85 text-xs sc-mono text-[#94A3B8]"
                    >
                      {fmt}
                    </li>
                  ))}
                </ul>
              </div>
              <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
                <button
                  type="button"
                  onClick={onAddFiles}
                  className="h-8 px-3.5 rounded-lg border border-white/[0.14] bg-[#131927] hover:border-white/[0.26] text-xs font-medium text-[#F8FAFC] cursor-pointer inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  + Add Files
                </button>
                <button
                  type="button"
                  onClick={onAddFolder}
                  className="h-8 px-3.5 rounded-lg border border-white/[0.12] bg-[#06080C]/85 hover:border-white/[0.26] text-xs font-medium text-[#CBD5E1] hover:text-[#F8FAFC] cursor-pointer inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  + Add Folder
                </button>
              </div>
            </div>
          ) : (
            <ul className="divide-y divide-white/[0.06]">
              {queue.items.map((item) => {
                const clickable = item.status === "done" && item.chart !== null;
                const progressPct =
                  item.status === "done"
                    ? 100
                    : Number.isFinite(item.progress)
                      ? Math.max(0, Math.min(100, Math.round(item.progress * 100)))
                      : 0;
                return (
                  <li
                    key={item.id}
                    onClick={() => {
                      if (clickable && item.chart) onOpenChart(item.chart);
                    }}
                    className={`px-3 sm:px-4 py-3 flex flex-wrap sm:flex-nowrap items-center gap-2.5 sm:gap-3 min-w-0 ${
                      clickable
                        ? "hover:bg-white/[0.04] cursor-pointer transition"
                        : ""
                    }`}
                  >
                    <div className="min-w-0 basis-full sm:basis-0 sm:flex-1 space-y-1">
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="text-sm font-medium text-[#F8FAFC] truncate">
                          {item.title}
                        </span>
                        <span className="text-xs sc-mono text-[#94A3B8] shrink-0">
                          {item.filename.split(".").pop()?.toUpperCase() || "AUDIO"}
                        </span>
                        {item.chart && (
                          <span className="text-xs sc-mono text-[#CBD5E1] shrink-0 tabular-nums">
                            {Math.round(item.chart.bpm)} BPM
                          </span>
                        )}
                      </div>
                      {item.status === "running" && item.message && (
                        <div
                          role="status"
                          aria-live="polite"
                          aria-atomic="true"
                          title={item.message}
                          className="text-xs text-[#94A3B8] truncate"
                        >
                          {item.message}
                        </div>
                      )}
                      <div
                        role="progressbar"
                        aria-label={`${item.title} progress`}
                        aria-valuemin={0}
                        aria-valuemax={100}
                        aria-valuenow={progressPct}
                        aria-valuetext={`${progressPct}%`}
                        className="h-1 rounded-full bg-white/[0.07] overflow-hidden"
                      >
                        <div
                          className={`h-full rounded-full transition-all duration-150 ${
                            item.status === "done"
                              ? "bg-[#10B981]"
                              : item.status === "error"
                                ? "bg-[#FF3B5C]"
                                : "bg-[#38BDF8]"
                          }`}
                          style={{
                            width: `${progressPct}%`,
                          }}
                        />
                      </div>
                      {item.error && (
                        <div
                          role="alert"
                          title={item.error}
                          className="text-xs text-[#FF8FA3] line-clamp-2 break-words"
                        >
                          {item.error}
                        </div>
                      )}
                    </div>

                    <span
                      className={`px-2 py-0.5 rounded-md border text-xs sc-mono capitalize shrink-0 ${STATUS_STYLE[item.status]}`}
                    >
                      {item.status}
                    </span>

                    {item.status !== "running" && (
                      <div
                        className="flex items-center gap-1 shrink-0 ml-auto sm:ml-0"
                        onClick={(e) => e.stopPropagation()}
                      >
                        {clickable && item.chart && (
                          <button
                            type="button"
                            aria-label={`Open ${item.title}`}
                            onClick={() => onOpenChart(item.chart!)}
                            className="h-7 px-2.5 rounded-lg border border-white/[0.14] bg-[#131927] hover:border-white/[0.28] text-xs font-medium text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                          >
                            Open
                          </button>
                        )}
                        {(item.status === "error" || item.status === "cancelled") && (
                          <button
                            type="button"
                            aria-label={`Retry ${item.title}`}
                            onClick={() => onRetryItem(item.id)}
                            className="h-7 px-2.5 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.24] text-xs text-[#E2E8F0] inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                          >
                            Retry
                          </button>
                        )}
                        <button
                          type="button"
                          aria-label={`Remove ${item.title}`}
                          onClick={() => onRemoveItem(item.id)}
                          className="w-7 h-7 rounded-lg text-[#94A3B8] hover:text-[#FF8FA3] hover:bg-[#FF3B5C]/10 inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
                            <line x1="18" y1="6" x2="6" y2="18" />
                            <line x1="6" y1="6" x2="18" y2="18" />
                          </svg>
                        </button>
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </section>

      {/* Step 3: Anchored Batch Action Bar */}
      <div
        role="region"
        aria-label="Batch actions"
        className="rounded-2xl border border-white/[0.08] bg-[#0C1019] px-4 py-3 flex flex-wrap items-center justify-between gap-3 shrink-0"
      >
        <div
          role="status"
          aria-live="polite"
          aria-atomic="true"
          className="text-xs text-[#94A3B8] min-w-0 tabular-nums"
        >
          {isRunning ? (
            <span className="inline-flex items-center gap-2 text-[#E2E8F0]">
              <span
                className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                  queue.status === "paused"
                    ? "bg-[#F59E0B]"
                    : "bg-[#38BDF8] animate-pulse"
                }`}
                aria-hidden="true"
              />
              <span>
                {queue.status === "paused"
                  ? `Paused (${doneCount} of ${queue.items.length} done)`
                  : `Processing ${doneCount} of ${queue.items.length} ${queue.items.length === 1 ? "track" : "tracks"}…`}
              </span>
            </span>
          ) : queue.items.length === 0 ? (
            <span>Add audio files or a folder to build a pack</span>
          ) : hasQueued && offlineBlocked ? (
            <span className="inline-flex items-center gap-2 text-[#7DD3FC]">
              <span className="w-1.5 h-1.5 rounded-full bg-[#38BDF8] shrink-0" aria-hidden="true" />
              <span>
                {!offlineEngineInstalled
                  ? "Install the Offline AI engine to start"
                  : "Switch to Offline mode to start"}
              </span>
            </span>
          ) : hasQueued && outputMissing ? (
            <span className="inline-flex items-center gap-2 text-[#FBBF24]">
              <span className="w-1.5 h-1.5 rounded-full bg-[#F59E0B] shrink-0" aria-hidden="true" />
              <span>Choose an output folder to start</span>
            </span>
          ) : hasQueued ? (
            <span className="inline-flex items-center gap-2 text-[#E2E8F0]">
              <span className="w-1.5 h-1.5 rounded-full bg-[#10B981] shrink-0" aria-hidden="true" />
              <span>
                {queuedCount} {queuedCount === 1 ? "track" : "tracks"} ready
              </span>
            </span>
          ) : (
            <span>
              {[
                `${doneCount} of ${queue.items.length} completed`,
                errorCount > 0
                  ? `${errorCount} failed`
                  : null,
                cancelledCount > 0
                  ? `${cancelledCount} cancelled`
                  : null,
              ]
                .filter(Boolean)
                .join(", ")}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {isRunning ? (
            <>
              <button
                type="button"
                onClick={queue.status === "paused" ? onResume : onPause}
                className="h-8 px-3.5 rounded-lg border border-[#F59E0B]/45 bg-[#F59E0B]/10 hover:border-[#F59E0B]/70 text-xs font-semibold text-[#FBBF24] cursor-pointer whitespace-nowrap inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                {queue.status === "paused" ? "Resume" : "Pause"}
              </button>
              <button
                type="button"
                onClick={onCancel}
                className="h-8 px-3.5 rounded-lg border border-[#FF3B5C]/45 bg-[#FF3B5C]/12 hover:border-[#FF3B5C]/70 text-xs font-semibold text-[#FF8FA3] hover:text-[#FECDD3] cursor-pointer whitespace-nowrap inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Cancel
              </button>
            </>
          ) : (
            <button
              type="button"
              disabled={!canStart}
              onClick={onStart}
              className="btn-accent h-8 px-4 rounded-lg text-xs font-semibold cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed whitespace-nowrap inline-flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
            >
              Start Batch
            </button>
          )}
        </div>
      </div>
      </div>
    </main>
    </div>
  );
}
