import { useState } from "react";
import { formatBytes } from "../api";
import type {
  AccelerationEvent,
  DesktopSettings,
  ModelDownloadEvent,
  ModelsOverview,
  QualityPreset,
} from "../types";

export function formatLoadedPresetLabel(raw: string | null | undefined): string {
  if (!raw) return "";
  const base = raw.split("|")[0].trim().toLowerCase();
  if (base === "fast") return "Fast";
  if (base === "champion") return "Studio Best";
  if (base === "default") return "Fallback";
  if (base === "custom") return "Custom";
  return base || "Custom";
}

const PRESET_SUMMARIES: Record<string, string> = {
  fast: "Lighter preset for fast generation and smaller downloads.",
  champion:
    "Multi-model ensemble for highest chart polish (larger download, slower).",
};

export interface ModelsViewProps {
  models: ModelsOverview | null;
  settings: DesktopSettings;
  download: ModelDownloadEvent | null;
  acceleration: AccelerationEvent | null;
  busy: boolean;
  onUnload: () => void;
  onToggleForceCpu: (next: boolean) => void;
  onEnableGpu: () => void;
  onImportFolder: () => void;
  onDownloadPreset: (preset: QualityPreset) => void;
  onRemovePreset: (preset: "fast" | "champion" | "all") => void;
  onPickCustomOnset: () => void;
  onClearCustomOnset: () => void;
  onPickCustomArrow: () => void;
  onClearCustomArrow: () => void;
  onClearCache: () => void;
}

export function ModelsView({
  models,
  settings,
  download,
  acceleration,
  busy,
  onUnload,
  onToggleForceCpu,
  onEnableGpu,
  onImportFolder,
  onDownloadPreset,
  onRemovePreset,
  onPickCustomOnset,
  onClearCustomOnset,
  onPickCustomArrow,
  onClearCustomArrow,
  onClearCache,
}: ModelsViewProps) {
  const [confirmClear, setConfirmClear] = useState(false);
  const [confirmRemoveAll, setConfirmRemoveAll] = useState(false);
  const [confirmRemovePreset, setConfirmRemovePreset] = useState<string | null>(null);
  const [confirmGpu, setConfirmGpu] = useState(false);

  const hw = models?.hardware;
  const session = models?.session;
  const disk = models?.disk;
  const presets = (models?.presets ?? []).filter(
    (p) => p.key !== "custom" && p.key !== "default",
  );
  const accelRunning =
    acceleration !== null &&
    (acceleration.status === "running" || acceleration.status === "relaunching");
  const anyDownloading = download !== null && download.status === "running";
  const detectedGpuShort = hw?.nvidia_gpu_name
    ? hw.nvidia_gpu_name.replace(/^NVIDIA\s+/i, "")
    : null;

  return (
    <div className="flex-1 min-h-0 overflow-y-auto sc-scroll p-4 lg:p-6">
      <div className="max-w-4xl mx-auto space-y-5">
        {/* Hardware Card */}
        <section className="rounded-2xl border border-white/[0.08] bg-[#0C1019] p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="space-y-1 min-w-0">
              <div className="flex items-center gap-2">
                <span
                  className="w-2 h-2 rounded-full shrink-0"
                  style={{
                    backgroundColor: session?.warm_preset ? "#10B981" : "#475569",
                  }}
                />
                <span className="text-sm font-semibold text-[#F8FAFC] truncate">
                  {hw ? `${hw.device_type.toUpperCase()} · ${hw.device_name}` : "Hardware"}
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-3 text-xs sc-mono text-[#94A3B8] tabular-nums">
                <span>PyTorch {hw?.torch_version ?? "..."}</span>
                {detectedGpuShort && !hw?.cuda_available && (
                  <span className="text-[#7DD3FC]">GPU available: {detectedGpuShort}</span>
                )}
                {session?.vram_mb !== null && session?.vram_mb !== undefined && (
                  <span>VRAM {Math.round(session.vram_mb)} MB</span>
                )}
                <span>
                  {session?.warm_preset
                    ? `Loaded: ${formatLoadedPresetLabel(session.warm_preset)}`
                    : "Idle"}
                </span>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 shrink-0">
              {hw?.can_install_cuda &&
                (confirmGpu ? (
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      onClick={() => setConfirmGpu(false)}
                      className="h-8 px-2.5 rounded-lg text-xs text-[#94A3B8] hover:text-white cursor-pointer"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      disabled={busy || accelRunning}
                      onClick={() => {
                        setConfirmGpu(false);
                        onEnableGpu();
                      }}
                      className="btn-accent h-8 px-3 rounded-lg text-xs font-semibold cursor-pointer disabled:opacity-50 inline-flex items-center justify-center"
                    >
                      Install CUDA (~2.5 GB)
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    disabled={busy || accelRunning}
                    onClick={() => setConfirmGpu(true)}
                    className="h-8 px-3 rounded-lg border border-[#38BDF8]/50 bg-[#131927] hover:border-[#38BDF8] text-xs font-semibold text-[#7DD3FC] cursor-pointer disabled:opacity-40 inline-flex items-center justify-center"
                  >
                    {accelRunning ? "Installing GPU…" : "Enable GPU"}
                  </button>
                ))}
              {(hw?.cuda_available || hw?.mps_available || settings.force_cpu) && (
                <label
                  title="Run chart generation on CPU instead of GPU"
                  className="inline-flex items-center gap-2 h-8 px-3 rounded-lg border border-white/[0.1] bg-[#06080C] text-xs text-[#E2E8F0] cursor-pointer select-none"
                >
                  <input
                    type="checkbox"
                    checked={settings.force_cpu}
                    onChange={(e) => onToggleForceCpu(e.target.checked)}
                    className="w-3.5 h-3.5 m-0 shrink-0 accent-[#2563EB]"
                  />
                  <span>Force CPU</span>
                </label>
              )}
              <span
                className="inline-flex"
                title={
                  session?.warm_preset
                    ? "Free GPU and system memory by unloading active models (keeps all downloaded files on disk)"
                    : "No models are loaded in memory right now. Once you generate a song, click Unload to free GPU and RAM memory without deleting any files."
                }
              >
                <button
                  type="button"
                  disabled={busy || !session?.warm_preset}
                  onClick={onUnload}
                  className="h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.25] text-xs font-medium text-[#E2E8F0] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed inline-flex items-center justify-center"
                >
                  Unload
                </button>
              </span>
              <button
                type="button"
                disabled={busy}
                onClick={onImportFolder}
                title="Copy existing StepCOVNet model files from a local folder into this app"
                className="btn-accent h-8 px-3 rounded-lg text-xs font-semibold cursor-pointer disabled:opacity-50 inline-flex items-center justify-center"
              >
                Import Folder
              </button>
            </div>
          </div>

          {acceleration && (
            <div className="pt-1 space-y-1.5">
              {accelRunning && (
                <div className="h-1.5 rounded-full bg-white/[0.08] overflow-hidden">
                  <div
                    className="h-full bg-[#38BDF8] rounded-full transition-all duration-200 animate-pulse"
                    style={{
                      width: `${Math.max(15, Math.round(acceleration.progress * 100))}%`,
                    }}
                  />
                </div>
              )}
              <div
                className={`text-xs sc-mono ${
                  acceleration.status === "error"
                    ? "text-[#FF5C77]"
                    : acceleration.status === "done"
                      ? "text-[#34D399]"
                      : "text-[#94A3B8]"
                }`}
              >
                {acceleration.error || acceleration.message}
              </div>
            </div>
          )}
        </section>

        {/* Presets Grid */}
        <section className="space-y-2.5">
          <span className="text-xs font-medium text-[#94A3B8]">Presets</span>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {presets.map((preset) => {
              const isDownloading =
                download !== null &&
                download.preset === preset.key &&
                download.status === "running";
              return (
                <div
                  key={preset.key}
                  className="rounded-2xl border border-white/[0.08] bg-[#0C1019] p-4 flex flex-col gap-3 min-w-0"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-sm font-semibold text-[#F8FAFC] truncate">
                        {preset.label}
                      </div>
                      <div className="text-xs sc-mono text-[#64748B] tabular-nums">
                        {preset.ready
                          ? `${formatBytes(preset.total_bytes)} · ${preset.file_count} files`
                          : preset.ready_file_count && preset.ready_file_count > 0
                            ? `${preset.ready_file_count}/${preset.file_count} files on disk`
                            : `${preset.file_count} files`}
                      </div>
                    </div>
                    <span
                      className={`px-2 py-0.5 rounded-md border text-xs sc-mono shrink-0 ${
                        preset.ready
                          ? "border-[#10B981]/40 bg-[#10B981]/10 text-[#34D399]"
                          : "border-[#F59E0B]/40 bg-[#F59E0B]/10 text-[#FBBF24]"
                      }`}
                    >
                      {preset.ready ? "Offline ✓" : "Not Downloaded"}
                    </span>
                  </div>

                  {PRESET_SUMMARIES[preset.key] && (
                    <p className="text-xs leading-relaxed text-[#94A3B8]">
                      {PRESET_SUMMARIES[preset.key]}
                    </p>
                  )}

                  {preset.ready && (
                    <div className="text-xs sc-mono text-[#64748B]">
                      SHA-256: {preset.sha_verified ? "Verified" : "Unchecked"}
                    </div>
                  )}

                  {isDownloading && download && (
                    <div className="space-y-1.5">
                      <div className="h-1.5 rounded-full bg-white/[0.08] overflow-hidden">
                        <div
                          className="h-full bg-[#38BDF8] rounded-full transition-all duration-150"
                          style={{ width: `${Math.round(download.progress * 100)}%` }}
                        />
                      </div>
                      <div className="flex items-center justify-between text-xs sc-mono text-[#94A3B8] tabular-nums gap-2">
                        <span className="truncate">
                          {download.message || download.current_file}
                        </span>
                        <span className="shrink-0">
                          {Math.round(download.progress * 100)}%
                        </span>
                      </div>
                    </div>
                  )}

                  <div className="mt-auto pt-1">
                    {(() => {
                      const canDownload = !preset.ready && preset.mirror_available;
                      const removablePreset =
                        preset.key === "fast" || preset.key === "champion"
                          ? preset.key
                          : null;
                      const hasRemovableFiles =
                        removablePreset !== null &&
                        (preset.removable_bytes !== undefined
                          ? preset.removable_bytes > 0
                          : preset.ready);
                      const isConfirmingRemove =
                        removablePreset !== null &&
                        confirmRemovePreset === removablePreset;

                      if (isConfirmingRemove && removablePreset) {
                        return (
                          <div className="flex items-center justify-end gap-2">
                            <button
                              type="button"
                              onClick={() => setConfirmRemovePreset(null)}
                              className="px-3 py-2 rounded-lg text-xs text-[#94A3B8] hover:text-white cursor-pointer"
                            >
                              Cancel
                            </button>
                            <button
                              type="button"
                              disabled={busy || anyDownloading}
                              onClick={() => {
                                setConfirmRemovePreset(null);
                                onRemovePreset(removablePreset);
                              }}
                              className="px-3 py-2 rounded-lg border border-[#FF3B5C]/55 bg-[#FF3B5C]/15 text-xs font-semibold text-[#FF5C77] cursor-pointer disabled:opacity-40"
                            >
                              Confirm Remove
                            </button>
                          </div>
                        );
                      }

                      if (preset.ready) {
                        if (preset.shared_only) {
                          return (
                            <p
                              title="These files are also used by Studio Best. Remove Studio Best first to free them."
                              className="py-1.5 text-center text-xs text-[#94A3B8]"
                            >
                              Included with Studio Best
                            </p>
                          );
                        }
                        if (!hasRemovableFiles) {
                          return (
                            <p
                              title="These models live in another folder outside StepCOVNet, so they won't be deleted from here."
                              className="py-1.5 text-center text-xs text-[#94A3B8]"
                            >
                              Loaded outside app folder · manage on disk
                            </p>
                          );
                        }
                        return (
                          <button
                            type="button"
                            disabled={busy || anyDownloading}
                            title="Remove this preset's downloaded checkpoints to free disk space"
                            onClick={() => {
                              setConfirmRemoveAll(false);
                              setConfirmClear(false);
                              setConfirmRemovePreset(removablePreset);
                            }}
                            className="w-full py-2 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-[#FF3B5C]/55 hover:text-[#FF5C77] text-xs font-medium text-[#E2E8F0] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition"
                          >
                            Remove
                          </button>
                        );
                      }

                      const label = isDownloading
                        ? "Downloading…"
                        : canDownload
                          ? "Download"
                          : "Import Folder";
                      return (
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            disabled={busy || isDownloading}
                            onClick={() => {
                              if (canDownload) {
                                onDownloadPreset(preset.key);
                              } else {
                                onImportFolder();
                              }
                            }}
                            className="flex-1 py-2 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-[#38BDF8]/60 text-xs font-medium text-[#F8FAFC] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition"
                          >
                            {label}
                          </button>
                          {hasRemovableFiles && !anyDownloading && (
                            <button
                              type="button"
                              disabled={busy}
                              title="Remove partial files on disk for this preset"
                              onClick={() => {
                                setConfirmRemoveAll(false);
                                setConfirmClear(false);
                                setConfirmRemovePreset(removablePreset);
                              }}
                              className="px-3 py-2 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-[#FF3B5C]/55 hover:text-[#FF5C77] text-xs font-medium text-[#CBD5E1] cursor-pointer disabled:opacity-40 transition shrink-0"
                            >
                              Remove
                            </button>
                          )}
                        </div>
                      );
                    })()}
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* Custom Checkpoints */}
        <section className="rounded-2xl border border-white/[0.08] bg-[#0C1019] p-4 space-y-3">
          <span className="text-xs font-medium text-[#94A3B8]">Custom Models</span>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <div className="space-y-1 min-w-0">
              <div className="text-xs text-[#94A3B8]">Onset (.pt)</div>
              <div className="flex items-center gap-1.5">
                <div className="flex-1 min-w-0 h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.1] text-xs sc-mono text-[#CBD5E1] flex items-center truncate">
                  <span className="truncate">{settings.onset_model_path || "None"}</span>
                </div>
                <button
                  type="button"
                  onClick={onPickCustomOnset}
                  className="h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-[#38BDF8]/60 text-xs text-[#F8FAFC] shrink-0 cursor-pointer inline-flex items-center justify-center"
                >
                  Browse
                </button>
                {settings.onset_model_path && (
                  <button
                    type="button"
                    aria-label="Clear custom onset model"
                    title="Clear custom onset model"
                    onClick={onClearCustomOnset}
                    className="w-8 h-8 rounded-lg border border-white/[0.1] bg-[#06080C] hover:border-[#FF3B5C]/55 hover:text-[#FF5C77] text-xs text-[#94A3B8] shrink-0 cursor-pointer inline-flex items-center justify-center transition"
                  >
                    ×
                  </button>
                )}
              </div>
            </div>
            <div className="space-y-1 min-w-0">
              <div className="text-xs text-[#94A3B8]">Arrow (.pt)</div>
              <div className="flex items-center gap-1.5">
                <div className="flex-1 min-w-0 h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.1] text-xs sc-mono text-[#CBD5E1] flex items-center truncate">
                  <span className="truncate">{settings.arrow_model_path || "None"}</span>
                </div>
                <button
                  type="button"
                  onClick={onPickCustomArrow}
                  className="h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-[#38BDF8]/60 text-xs text-[#F8FAFC] shrink-0 cursor-pointer inline-flex items-center justify-center"
                >
                  Browse
                </button>
                {settings.arrow_model_path && (
                  <button
                    type="button"
                    aria-label="Clear custom arrow model"
                    title="Clear custom arrow model"
                    onClick={onClearCustomArrow}
                    className="w-8 h-8 rounded-lg border border-white/[0.1] bg-[#06080C] hover:border-[#FF3B5C]/55 hover:text-[#FF5C77] text-xs text-[#94A3B8] shrink-0 cursor-pointer inline-flex items-center justify-center transition"
                  >
                    ×
                  </button>
                )}
              </div>
            </div>
          </div>
        </section>

        {/* Storage Footprint */}
        {(() => {
          const hasLocalModels = (disk?.models_bytes ?? 0) > 0;
          const hasLocalCache = (disk?.cache_bytes ?? 0) > 0;
          const hasExternalReady = presets.some(
            (p) => p.ready && (p.removable_bytes ?? 0) === 0 && !p.shared_only,
          );
          return (
            <section className="rounded-2xl border border-white/[0.08] bg-[#0C1019] p-4 flex flex-wrap items-center justify-between gap-4">
              <div className="flex flex-wrap items-center gap-6 text-xs sc-mono tabular-nums">
                <div title="Installed StepCOVNet checkpoints and audio analysis models on disk (preserved when clearing cache)">
                  <span className="text-[#94A3B8] mr-2">Models</span>
                  <span className="text-[#F8FAFC] font-semibold">
                    {!hasLocalModels && hasExternalReady
                      ? "Outside app folder"
                      : formatBytes(disk?.models_bytes ?? 0)}
                  </span>
                </div>
                <div title="Temporary song feature caches, previews, covers, and installer wheel cache (safe to clear; preserves models)">
                  <span className="text-[#94A3B8] mr-2">Cache</span>
                  <span className="text-[#F8FAFC] font-semibold">
                    {formatBytes(disk?.cache_bytes ?? 0)}
                  </span>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2 shrink-0">
                {!hasLocalModels && !hasLocalCache ? (
                  <span className="text-xs text-[#94A3B8]">
                    {hasExternalReady
                      ? "Models are managed outside this app folder"
                      : "Nothing downloaded yet"}
                  </span>
                ) : (
                  <>
                    {hasLocalModels &&
                      (confirmRemoveAll ? (
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => setConfirmRemoveAll(false)}
                            className="px-3 py-1.5 rounded-lg text-xs text-[#94A3B8] hover:text-white cursor-pointer"
                          >
                            Cancel
                          </button>
                          <button
                            type="button"
                            disabled={busy || anyDownloading}
                            onClick={() => {
                              setConfirmRemoveAll(false);
                              onRemovePreset("all");
                            }}
                            className="px-3 py-1.5 rounded-lg border border-[#FF3B5C]/55 bg-[#FF3B5C]/15 text-xs font-semibold text-[#FF5C77] cursor-pointer disabled:opacity-40"
                          >
                            Confirm Remove All
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          disabled={busy || anyDownloading}
                          title="Remove all downloaded checkpoints and audio analysis models to free disk space"
                          onClick={() => {
                            setConfirmClear(false);
                            setConfirmRemovePreset(null);
                            setConfirmRemoveAll(true);
                          }}
                          className="px-3 py-1.5 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-[#FF3B5C]/55 hover:text-[#FF5C77] text-xs font-medium text-[#E2E8F0] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                        >
                          Remove Models
                        </button>
                      ))}

                    {hasLocalCache &&
                      (confirmClear ? (
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => setConfirmClear(false)}
                            className="px-3 py-1.5 rounded-lg text-xs text-[#94A3B8] hover:text-white cursor-pointer"
                          >
                            Cancel
                          </button>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => {
                              setConfirmClear(false);
                              onClearCache();
                            }}
                            className="px-3 py-1.5 rounded-lg border border-[#FF3B5C]/55 bg-[#FF3B5C]/15 text-xs font-semibold text-[#FF5C77] cursor-pointer disabled:opacity-40"
                          >
                            Confirm Clear
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => {
                            setConfirmRemoveAll(false);
                            setConfirmRemovePreset(null);
                            setConfirmClear(true);
                          }}
                          className="px-3 py-1.5 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-[#FF3B5C]/55 hover:text-[#FF5C77] text-xs font-medium text-[#E2E8F0] cursor-pointer disabled:opacity-40"
                        >
                          Clear Cache
                        </button>
                      ))}
                  </>
                )}
              </div>
            </section>
          );
        })()}
      </div>
    </div>
  );
}
