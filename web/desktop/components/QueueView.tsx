import { useState } from "react";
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

const STATUS_STYLE: Record<QueueItem["status"], string> = {
  queued: "text-[#94A3B8] border-white/[0.1] bg-white/[0.03]",
  running: "text-[#7DD3FC] border-[#38BDF8]/45 bg-[#38BDF8]/12",
  done: "text-[#34D399] border-[#10B981]/45 bg-[#10B981]/10",
  error: "text-[#FF5C77] border-[#FF3B5C]/45 bg-[#FF3B5C]/10",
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
  const [dragOver, setDragOver] = useState(false);
  const outputMissing = outputDir.trim().length === 0;
  const offlineBlocked = !offlineEngineInstalled || runMode === "online";
  const isRunning = queue.status === "running" || queue.status === "paused";
  const hasQueued = queue.items.some((it) => it.status === "queued");
  const canStart = hasQueued && !outputMissing && !isRunning && !offlineBlocked;

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        if (e.dataTransfer.files.length > 0) {
          onDropPaths(e.dataTransfer.files);
        }
      }}
      className={`flex-1 min-h-0 flex flex-col p-4 lg:p-6 gap-4 overflow-hidden ${
        dragOver ? "ring-2 ring-inset ring-[#38BDF8]/60 bg-[#38BDF8]/[0.03]" : ""
      }`}
    >
      {offlineBlocked && (
        <div className="rounded-2xl border border-[#38BDF8]/35 bg-[#0A1120] px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="min-w-0 space-y-0.5">
            <div className="text-xs font-semibold text-[#F8FAFC]">
              {!offlineEngineInstalled
                ? "Batch packs require the Offline AI engine"
                : "Batch Queue runs in Offline mode"}
            </div>
            <div className="text-xs text-[#94A3B8]">
              {!offlineEngineInstalled
                ? "Install the local PyTorch engine and a model preset in Models to generate unlimited multi-song packs locally."
                : "Switch from Online mode to Offline mode to process queued songs locally with zero upload limits."}
            </div>
          </div>
          {onEnableOfflineMode && (
            <button
              type="button"
              onClick={onEnableOfflineMode}
              className="btn-accent h-8 px-3.5 rounded-lg text-xs font-semibold shrink-0 cursor-pointer inline-flex items-center justify-center"
            >
              {!offlineEngineInstalled
                ? "Install Offline Engine"
                : "Switch to Offline"}
            </button>
          )}
        </div>
      )}

      {/* Top Controls Bar */}
      <div className="rounded-2xl border border-white/[0.08] bg-[#0C1019] p-3 flex flex-wrap items-end gap-3">
        <label className="flex flex-col gap-1 min-w-0 basis-full sm:basis-0 sm:min-w-[160px] sm:flex-1">
          <span className="text-xs font-medium text-[#94A3B8]">Pack Name</span>
          <input
            type="text"
            value={packName}
            onChange={(e) => onPackNameChange(e.target.value)}
            placeholder="My Pack"
            className="w-full min-w-0 h-8 px-3 rounded-lg bg-[#06080C] border border-white/[0.12] text-xs text-[#F8FAFC] focus:border-[#38BDF8] focus:outline-none"
          />
        </label>

        <div className="flex flex-col gap-1 min-w-0 basis-full sm:basis-0 sm:min-w-[220px] sm:flex-[1.4]">
          <div className="flex items-center gap-1.5">
            <div className="flex-1 min-w-0 flex items-center justify-between">
              <span className="text-xs font-medium text-[#94A3B8]">Output Folder</span>
              {outputMissing && (
                <span className="text-xs sc-mono text-[#FBBF24]">Required</span>
              )}
            </div>
            <span className="w-[68px] shrink-0" aria-hidden="true" />
          </div>
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              value={outputDir}
              onChange={(e) => onOutputDirChange(e.target.value)}
              placeholder="Choose folder…"
              aria-label="Batch output folder"
              title={outputDir || undefined}
              className={`flex-1 min-w-0 h-8 px-2.5 rounded-lg border text-xs sc-mono focus:border-[#38BDF8] focus:outline-none ${
                outputMissing
                  ? "border-[#F59E0B]/40 bg-[#06080C] text-[#E2E8F0] placeholder:text-[#64748B]"
                  : "border-white/[0.1] bg-[#06080C] text-[#E2E8F0] placeholder:text-[#64748B]"
              }`}
            />
            <button
              type="button"
              onClick={onPickOutputDir}
              className="h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-[#38BDF8]/60 text-xs font-medium text-[#F8FAFC] shrink-0 cursor-pointer inline-flex items-center justify-center"
            >
              Browse
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <button
            type="button"
            onClick={onAddFiles}
            className="h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.25] text-xs font-medium text-[#F8FAFC] cursor-pointer whitespace-nowrap inline-flex items-center justify-center"
          >
            + Add
          </button>
          <button
            type="button"
            onClick={onAddFolder}
            className="h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.25] text-xs font-medium text-[#F8FAFC] cursor-pointer whitespace-nowrap inline-flex items-center justify-center"
          >
            + Folder
          </button>
          {isRunning ? (
            <>
              <button
                type="button"
                onClick={queue.status === "paused" ? onResume : onPause}
                className="h-8 px-3 rounded-lg border border-[#F59E0B]/45 bg-[#F59E0B]/10 text-xs font-semibold text-[#FBBF24] cursor-pointer whitespace-nowrap inline-flex items-center justify-center"
              >
                {queue.status === "paused" ? "Resume" : "Pause"}
              </button>
              <button
                type="button"
                onClick={onCancel}
                className="h-8 px-3 rounded-lg border border-[#FF3B5C]/45 bg-[#FF3B5C]/10 text-xs font-semibold text-[#FF5C77] cursor-pointer whitespace-nowrap inline-flex items-center justify-center"
              >
                Cancel
              </button>
            </>
          ) : (
            <button
              type="button"
              disabled={!canStart}
              onClick={onStart}
              className="btn-accent h-8 px-4 rounded-lg text-xs font-semibold cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed whitespace-nowrap inline-flex items-center justify-center"
            >
              Start
            </button>
          )}
          {queue.items.length > 0 && !isRunning && (
            <button
              type="button"
              onClick={onClear}
              className="h-8 px-2.5 rounded-lg text-xs text-[#94A3B8] hover:text-white cursor-pointer whitespace-nowrap inline-flex items-center justify-center"
            >
              Clear
            </button>
          )}
        </div>
      </div>

      {/* Queue List */}
      <div className="flex-1 min-h-0 overflow-y-auto sc-scroll rounded-2xl border border-white/[0.08] bg-[#0C1019]/70">
        {queue.items.length === 0 ? (
          <div className="h-full min-h-[260px] flex flex-col items-center justify-center gap-3 text-center p-6">
            <div className="text-sm font-semibold text-[#F8FAFC]">Drop tracks</div>
            <div className="text-xs sc-mono text-[#64748B]">
              MP3 · WAV · OGG · FLAC · M4A
            </div>
            <button
              type="button"
              onClick={onAddFiles}
              className="mt-1 px-4 py-2 rounded-xl border border-white/[0.14] bg-[#131927] hover:border-[#38BDF8]/60 text-xs font-medium text-[#F8FAFC] cursor-pointer"
            >
              + Add Files
            </button>
          </div>
        ) : (
          <ul className="divide-y divide-white/[0.06]">
            {queue.items.map((item) => {
              const clickable = item.status === "done" && item.chart !== null;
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
                      <span className="text-xs sc-mono text-[#64748B] shrink-0">
                        {item.filename.split(".").pop()?.toUpperCase() || "AUDIO"}
                      </span>
                      {item.chart && (
                        <span className="text-xs sc-mono text-[#7DD3FC] shrink-0 tabular-nums">
                          {Math.round(item.chart.bpm)} BPM
                        </span>
                      )}
                    </div>
                    {item.status === "running" && item.message && (
                      <div
                        role="status"
                        title={item.message}
                        className="text-xs text-[#94A3B8] truncate"
                      >
                        {item.message}
                      </div>
                    )}
                    <div className="h-1 rounded-full bg-white/[0.07] overflow-hidden">
                      <div
                        className={`h-full rounded-full transition-all duration-150 ${
                          item.status === "done"
                            ? "bg-[#10B981]"
                            : item.status === "error"
                              ? "bg-[#FF3B5C]"
                              : "bg-[#38BDF8]"
                        }`}
                        style={{
                          width: `${
                            item.status === "done"
                              ? 100
                              : Math.max(0, Math.min(100, Math.round(item.progress * 100)))
                          }%`,
                        }}
                      />
                    </div>
                    {item.error && (
                      <div className="text-xs text-[#FF5C77] truncate">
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
                          className="h-7 px-2.5 rounded-lg border border-[#38BDF8]/40 bg-[#38BDF8]/10 hover:border-[#38BDF8] text-xs font-medium text-[#7DD3FC] hover:text-white inline-flex items-center justify-center cursor-pointer transition"
                        >
                          Open
                        </button>
                      )}
                      {(item.status === "error" || item.status === "cancelled") && (
                        <button
                          type="button"
                          onClick={() => onRetryItem(item.id)}
                          className="px-2 py-1 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-[#38BDF8]/60 text-xs text-[#E2E8F0] cursor-pointer"
                        >
                          Retry
                        </button>
                      )}
                      <button
                        type="button"
                        aria-label={`Remove ${item.title}`}
                        onClick={() => onRemoveItem(item.id)}
                        className="w-7 h-7 rounded-lg text-[#64748B] hover:text-white hover:bg-white/[0.06] inline-flex items-center justify-center cursor-pointer"
                      >
                        ×
                      </button>
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </div>
  );
}
