import { useEffect, useRef, useState } from "react";
import { formatBytes } from "../api";
import type {
  AccelerationBackend,
  AccelerationEvent,
  DesktopSettings,
  ModelDownloadEvent,
  ModelsOverview,
  QualityPreset,
} from "../types";
import { formatLoadedPresetLabel } from "./HardwareMenu";
import { Tooltip } from "./Tooltip";

export { formatLoadedPresetLabel };

const PRESET_SUMMARIES: Record<string, string> = {
  fast: "Builds charts faster with a smaller download.",
  champion: "Highest chart quality; takes longer to generate.",
};

export interface ModelsViewProps {
  models: ModelsOverview | null;
  settings: DesktopSettings;
  download: ModelDownloadEvent | null;
  acceleration?: AccelerationEvent | null;
  busy: boolean;
  onImportFolder: () => void;
  onDownloadPreset: (preset: QualityPreset) => void;
  onInstallOfflineEngine?: (
    backend: AccelerationBackend,
    downloadPreset?: "fast" | "champion",
  ) => void;
  onRemovePreset: (preset: "fast" | "champion" | "encoders" | "all") => void;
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
  acceleration = null,
  busy,
  onImportFolder,
  onDownloadPreset,
  onInstallOfflineEngine,
  onRemovePreset,
  onPickCustomOnset,
  onClearCustomOnset,
  onPickCustomArrow,
  onClearCustomArrow,
  onClearCache,
}: ModelsViewProps) {
  const [confirmClear, setConfirmClear] = useState(false);
  const [confirmRemoveScope, setConfirmRemoveScope] = useState<
    "encoders" | "all" | null
  >(null);
  const [confirmRemovePreset, setConfirmRemovePreset] = useState<string | null>(null);
  const cancelConfirmRef = useRef<HTMLButtonElement | null>(null);
  const presetRemoveBtnRefs = useRef<Record<string, HTMLButtonElement | null>>({});
  const removeAllBtnRef = useRef<HTMLButtonElement | null>(null);
  const clearCacheBtnRef = useRef<HTMLButtonElement | null>(null);
  const restoreTriggerOnCancelRef = useRef(false);
  const prevConfirmKeyRef = useRef<string | null>(null);

  const disk = models?.disk;
  const hw = models?.hardware ?? null;
  const offlineEngineInstalled = hw?.offline_engine_installed !== false;
  const canInstallOffline = Boolean(hw?.can_install_offline_engine);
  const accelRunning =
    acceleration !== null &&
    (acceleration.status === "running" || acceleration.status === "relaunching");
  const accelCpuRunning = accelRunning && acceleration?.backend === "offline_cpu";
  const accelCudaRunning = accelRunning && acceleration?.backend === "offline_cuda";
  const presets = (models?.presets ?? []).filter(
    (p) => p.key !== "custom" && p.key !== "default",
  );
  const anyDownloading = download !== null && download.status === "running";
  const anyPresetMissing = presets.some((p) => !p.ready);

  const clampBytes = (v: number | undefined): number =>
    typeof v === "number" && Number.isFinite(v) && v > 0 ? v : 0;
  const encodersBytes = clampBytes(disk?.encoders_bytes);
  const modelsBytes = clampBytes(disk?.models_bytes);
  const presetsBytes =
    disk?.presets_bytes !== undefined
      ? clampBytes(disk.presets_bytes)
      : Math.max(0, modelsBytes - encodersBytes);
  const externalPresetsBytes = clampBytes(disk?.external_presets_bytes);
  const cacheBytes = clampBytes(disk?.cache_bytes);
  const hasLocalModels = modelsBytes > 0;
  const hasLocalPresets = presetsBytes > 0;
  const hasExternalPresets = externalPresetsBytes > 0;
  const hasLocalEncoders = encodersBytes > 0;
  const hasLocalCache = cacheBytes > 0;
  const onlyLocalEncoders = !hasLocalPresets && hasLocalEncoders;
  const currentRemoveScope: "encoders" | "all" | null = hasLocalModels
    ? onlyLocalEncoders
      ? "encoders"
      : "all"
    : null;

  const activeConfirmPreset =
    confirmRemovePreset !== null &&
    presets.some(
      (p) =>
        p.key === confirmRemovePreset &&
        (p.key === "fast" || p.key === "champion") &&
        !p.shared_only &&
        (p.removable_bytes !== undefined ? p.removable_bytes > 0 : p.ready) &&
        (p.ready || !anyDownloading),
    )
      ? confirmRemovePreset
      : null;
  const activeConfirmRemoveScope =
    confirmRemoveScope !== null && confirmRemoveScope === currentRemoveScope
      ? confirmRemoveScope
      : null;
  const activeConfirmKey: string | null = activeConfirmPreset
    ? `preset:${activeConfirmPreset}`
    : activeConfirmRemoveScope !== null
      ? `remove-${activeConfirmRemoveScope}`
      : confirmClear && hasLocalCache
        ? "clear-cache"
        : null;

  useEffect(() => {
    if (confirmRemovePreset !== null && activeConfirmPreset === null) {
      setConfirmRemovePreset(null);
    }
    if (confirmRemoveScope !== null && activeConfirmRemoveScope === null) {
      setConfirmRemoveScope(null);
    }
    if (confirmClear && !hasLocalCache) {
      setConfirmClear(false);
    }
  }, [
    confirmRemovePreset,
    activeConfirmPreset,
    confirmRemoveScope,
    activeConfirmRemoveScope,
    confirmClear,
    hasLocalCache,
  ]);

  useEffect(() => {
    const prev = prevConfirmKeyRef.current;
    prevConfirmKeyRef.current = activeConfirmKey;
    if (prev === activeConfirmKey) return;
    if (activeConfirmKey !== null) {
      cancelConfirmRef.current?.focus();
      return;
    }
    if (prev !== null && restoreTriggerOnCancelRef.current) {
      restoreTriggerOnCancelRef.current = false;
      const target = prev.startsWith("preset:")
        ? presetRemoveBtnRefs.current[prev.slice("preset:".length)]
        : prev.startsWith("remove-")
          ? removeAllBtnRef.current
          : prev === "clear-cache"
            ? clearCacheBtnRef.current
            : null;
      if (target && !target.disabled) {
        target.focus();
      }
      return;
    }
    restoreTriggerOnCancelRef.current = false;
  }, [activeConfirmKey]);

  useEffect(() => {
    if (!activeConfirmKey || typeof window === "undefined") return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" || e.code === "Escape") {
        if (e.defaultPrevented || e.repeat || e.metaKey || e.ctrlKey || e.altKey) {
          return;
        }
        // Yield to any open tooltip, dialog, modal, menu, or listbox overlay.
        if (
          typeof document !== "undefined" &&
          Array.from(
            document.querySelectorAll(
              '[role="tooltip"], [aria-modal="true"], [role="dialog"], [role="menu"], [role="listbox"]',
            ),
          ).some((el) => el.getClientRects().length > 0)
        ) {
          return;
        }
        e.preventDefault();
        e.stopPropagation();
        restoreTriggerOnCancelRef.current = true;
        setConfirmRemovePreset(null);
        setConfirmRemoveScope(null);
        setConfirmClear(false);
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [activeConfirmKey]);

  return (
    <div
      role="tabpanel"
      id="workspace-panel-models"
      aria-labelledby="workspace-tab-models"
      className="flex-1 min-h-0 flex flex-col overflow-hidden"
    >
    <main className="flex-1 min-h-0 overflow-y-auto sc-scroll p-4 lg:p-6">
      <div className="max-w-4xl mx-auto space-y-5">
        {/* Offline AI Engine Dependencies Card */}
        <section className="rounded-2xl border border-white/[0.08] bg-[#0C1019] p-4 space-y-3">
          <div className="flex items-start justify-between gap-3">
            <div className="flex-1 min-w-0 space-y-0.5">
              <div className="text-sm font-semibold text-[#F8FAFC]">
                Offline AI Engine
              </div>
              <p className="text-xs text-[#94A3B8]">
                {offlineEngineInstalled
                  ? "Installed on this PC for unlimited offline charts and batch packs."
                  : "Online mode works right away with no downloads. Install the offline engine to make unlimited charts and batch packs on this PC."}
              </p>
            </div>
            <span
              className={`px-2 py-0.5 rounded-md border text-xs sc-mono shrink-0 ${
                offlineEngineInstalled
                  ? "border-[#10B981]/40 bg-[#10B981]/10 text-[#34D399]"
                  : "border-[#F59E0B]/40 bg-[#F59E0B]/10 text-[#FBBF24]"
              }`}
            >
              {offlineEngineInstalled ? "Installed" : "Online Only"}
            </span>
          </div>

          {accelRunning && acceleration && (() => {
            const accelPct = Number.isFinite(acceleration.progress)
              ? Math.max(0, Math.min(100, Math.round(acceleration.progress * 100)))
              : 0;
            return (
              <div className="space-y-1.5">
                <div
                  role="progressbar"
                  aria-label="Offline engine setup progress"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={accelPct}
                  aria-valuetext={`${accelPct}%`}
                  className="h-1.5 rounded-full bg-white/[0.08] overflow-hidden"
                >
                  <div
                    className="h-full bg-[#38BDF8] rounded-full animate-pulse transition-all duration-150"
                    style={{
                      width: `${Math.max(15, accelPct)}%`,
                    }}
                  />
                </div>
                <div
                  role="status"
                  aria-live="polite"
                  aria-atomic="true"
                  className="text-xs sc-mono text-[#94A3B8]"
                >
                  {acceleration.message}
                </div>
              </div>
            );
          })()}

          {!offlineEngineInstalled && (
            <div className="flex flex-wrap items-center gap-2 pt-0.5">
              {canInstallOffline && onInstallOfflineEngine ? (
                <>
                  <button
                    type="button"
                    disabled={busy || accelRunning}
                    aria-busy={accelCpuRunning || undefined}
                    onClick={() => onInstallOfflineEngine("offline_cpu")}
                    className="btn-accent h-8 px-3.5 rounded-lg text-xs font-semibold cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed inline-flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
                  >
                    {accelCpuRunning
                      ? "Installing Offline Engine…"
                      : "Install Offline Engine (CPU)"}
                  </button>
                  {hw?.nvidia_gpu_name && (
                    <button
                      type="button"
                      disabled={busy || accelRunning}
                      aria-busy={accelCudaRunning || undefined}
                      onClick={() => onInstallOfflineEngine("offline_cuda")}
                      className="h-8 px-3.5 rounded-lg border border-white/[0.16] bg-[#131927] hover:border-white/[0.3] text-xs font-semibold text-[#F8FAFC] cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      {accelCudaRunning
                        ? "Installing GPU Engine…"
                        : `Install with NVIDIA GPU (${hw.nvidia_gpu_name.replace(/^NVIDIA\s+/i, "")})`}
                    </button>
                  )}
                </>
              ) : (
                <p className="text-xs text-[#94A3B8]">
                  Install the <code className="sc-mono text-[#CBD5E1]">stepcovnet[desktop]</code> extra in this Python environment to enable offline mode.
                </p>
              )}
            </div>
          )}
        </section>

        {/* Presets Grid */}
        <section className="space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-[#94A3B8]">Presets</span>
            {anyPresetMissing && (
              <Tooltip
                side="bottom"
                content="Offline install: copy Fast or Best preset files from a local folder instead of downloading."
              >
                <button
                  type="button"
                  disabled={busy}
                  onClick={onImportFolder}
                  className="h-7 px-2.5 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.26] text-xs font-medium text-[#E2E8F0] hover:text-white inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  Import offline folder
                </button>
              </Tooltip>
            )}
          </div>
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
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-sm font-semibold text-[#F8FAFC] truncate">
                        {preset.label}
                      </div>
                      <div className="text-xs sc-mono text-[#94A3B8] tabular-nums">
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
                      {preset.ready ? "Ready" : "Not Downloaded"}
                    </span>
                  </div>

                  {PRESET_SUMMARIES[preset.key] && (
                    <p className="text-xs leading-relaxed text-[#94A3B8]">
                      {PRESET_SUMMARIES[preset.key]}
                    </p>
                  )}

                  {preset.ready && (
                    <div className="inline-flex items-center gap-1.5 text-xs sc-mono text-[#94A3B8]">
                      {preset.sha_verified && (
                        <svg
                          width="13"
                          height="13"
                          viewBox="0 0 24 24"
                          fill="none"
                          stroke="#10B981"
                          strokeWidth="2.2"
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          aria-hidden="true"
                          className="shrink-0"
                        >
                          <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
                          <polyline points="9 12 11 14 15 10" />
                        </svg>
                      )}
                      <span>
                        SHA-256: {preset.sha_verified ? "Verified" : "Unchecked"}
                      </span>
                    </div>
                  )}

                  {isDownloading && download && (() => {
                    const dlPct = Number.isFinite(download.progress)
                      ? Math.max(
                          0,
                          Math.min(100, Math.round(download.progress * 100)),
                        )
                      : 0;
                    return (
                      <div className="space-y-1.5">
                        <div
                          role="progressbar"
                          aria-label={`${preset.label} download progress`}
                          aria-valuemin={0}
                          aria-valuemax={100}
                          aria-valuenow={dlPct}
                          aria-valuetext={`${dlPct}%`}
                          className="h-1.5 rounded-full bg-white/[0.08] overflow-hidden"
                        >
                          <div
                            className="h-full bg-[#38BDF8] rounded-full transition-all duration-150"
                            style={{ width: `${dlPct}%` }}
                          />
                        </div>
                        <div
                          role="status"
                          aria-live="polite"
                          aria-atomic="true"
                          className="flex items-center justify-between text-xs sc-mono text-[#94A3B8] tabular-nums gap-2"
                        >
                          <span className="truncate">
                            {download.message || download.current_file}
                          </span>
                          <span className="shrink-0">{dlPct}%</span>
                        </div>
                      </div>
                    );
                  })()}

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
                        activeConfirmPreset === removablePreset;

                      if (isConfirmingRemove && removablePreset) {
                        return (
                          <div className="flex items-center justify-end gap-2">
                            <button
                              ref={cancelConfirmRef}
                              type="button"
                              onClick={() => {
                                restoreTriggerOnCancelRef.current = true;
                                setConfirmRemovePreset(null);
                              }}
                              className="h-8 px-3 rounded-lg text-xs text-[#94A3B8] hover:text-white inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                            >
                              Cancel
                            </button>
                            <button
                              type="button"
                              disabled={busy || anyDownloading}
                              onClick={() => {
                                restoreTriggerOnCancelRef.current = false;
                                setConfirmRemovePreset(null);
                                onRemovePreset(removablePreset);
                              }}
                              className="h-8 px-3 rounded-lg border border-[#FF3B5C]/55 bg-[#FF3B5C]/15 text-xs font-semibold text-[#FF8FA3] hover:text-[#FECDD3] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                            >
                              Confirm Remove
                            </button>
                          </div>
                        );
                      }

                      if (preset.ready) {
                        if (preset.shared_only) {
                          return (
                            <div className="flex justify-end">
                              <Tooltip
                                side="bottom"
                                content="Shared with Best. Remove Best first to free these files."
                              >
                                <p className="min-h-8 flex items-center text-right text-xs text-[#94A3B8]">
                                  Included with Best
                                </p>
                              </Tooltip>
                            </div>
                          );
                        }
                        if (!hasRemovableFiles) {
                          return (
                            <div className="flex justify-end">
                              <Tooltip
                                side="bottom"
                                content="Stored in another folder outside StepCOVNet, so these files will not be deleted from here."
                              >
                                <p className="min-h-8 flex items-center text-right text-xs text-[#94A3B8]">
                                  Loaded outside app folder · manage on disk
                                </p>
                              </Tooltip>
                            </div>
                          );
                        }
                        return (
                          <div className="flex justify-end">
                            <Tooltip
                              side="bottom"
                              content="Delete this preset's downloaded files to free disk space."
                            >
                              <button
                                ref={(el) => {
                                  if (removablePreset) {
                                    presetRemoveBtnRefs.current[removablePreset] = el;
                                  }
                                }}
                                type="button"
                                disabled={busy || anyDownloading}
                                onClick={() => {
                                  restoreTriggerOnCancelRef.current = false;
                                  setConfirmRemoveScope(null);
                                  setConfirmClear(false);
                                  setConfirmRemovePreset(removablePreset);
                                }}
                                className="h-8 px-3 rounded-lg border border-[#FF3B5C]/25 bg-[#FF3B5C]/[0.06] hover:border-[#FF3B5C]/60 hover:bg-[#FF3B5C]/14 text-xs font-medium text-[#FF8FA3] hover:text-[#FECDD3] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                              >
                                Remove
                              </button>
                            </Tooltip>
                          </div>
                        );
                      }

                      const installWithModel =
                        !offlineEngineInstalled &&
                        canInstallOffline &&
                        Boolean(onInstallOfflineEngine) &&
                        (preset.key === "fast" || preset.key === "champion");
                      const label = isDownloading
                        ? "Downloading…"
                        : installWithModel
                          ? accelRunning
                            ? "Installing Engine…"
                            : `Install Engine + ${preset.label}`
                          : canDownload
                            ? "Download"
                            : "Import Folder";
                      return (
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            disabled={busy || isDownloading || accelRunning}
                            aria-busy={isDownloading || undefined}
                            onClick={() => {
                              if (
                                installWithModel &&
                                onInstallOfflineEngine &&
                                (preset.key === "fast" ||
                                  preset.key === "champion")
                              ) {
                                onInstallOfflineEngine(
                                  "offline_cpu",
                                  preset.key,
                                );
                              } else if (canDownload) {
                                onDownloadPreset(preset.key);
                              } else {
                                onImportFolder();
                              }
                            }}
                            className="flex-1 h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.26] text-xs font-medium text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                          >
                            {label}
                          </button>
                          {hasRemovableFiles && !anyDownloading && (
                            <Tooltip
                              side="bottom"
                              content="Delete partial download files for this preset."
                            >
                              <button
                                ref={(el) => {
                                  if (removablePreset) {
                                    presetRemoveBtnRefs.current[removablePreset] = el;
                                  }
                                }}
                                type="button"
                                disabled={busy}
                                onClick={() => {
                                  restoreTriggerOnCancelRef.current = false;
                                  setConfirmRemoveScope(null);
                                  setConfirmClear(false);
                                  setConfirmRemovePreset(removablePreset);
                                }}
                                className="h-8 px-3 rounded-lg border border-[#FF3B5C]/25 bg-[#FF3B5C]/[0.06] hover:border-[#FF3B5C]/60 hover:bg-[#FF3B5C]/14 text-xs font-medium text-[#FF8FA3] hover:text-[#FECDD3] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                              >
                                Remove
                              </button>
                            </Tooltip>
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
                <div
                  title={settings.onset_model_path || undefined}
                  className="flex-1 min-w-0 h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.1] text-xs sc-mono text-[#CBD5E1] flex items-center truncate"
                >
                  <span className="truncate">{settings.onset_model_path || "None"}</span>
                </div>
                <button
                  type="button"
                  disabled={busy}
                  onClick={onPickCustomOnset}
                  className="h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.24] text-xs text-[#F8FAFC] shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  Browse
                </button>
                {settings.onset_model_path && (
                  <Tooltip side="top" content="Clear custom onset model">
                    <button
                      type="button"
                      disabled={busy}
                      aria-label="Clear custom onset model"
                      onClick={onClearCustomOnset}
                      className="w-8 h-8 rounded-lg border border-white/[0.1] bg-[#06080C] hover:border-[#FF3B5C]/55 hover:text-[#FF8FA3] text-[#94A3B8] shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
                  </Tooltip>
                )}
              </div>
            </div>
            <div className="space-y-1 min-w-0">
              <div className="text-xs text-[#94A3B8]">Arrow (.pt)</div>
              <div className="flex items-center gap-1.5">
                <div
                  title={settings.arrow_model_path || undefined}
                  className="flex-1 min-w-0 h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.1] text-xs sc-mono text-[#CBD5E1] flex items-center truncate"
                >
                  <span className="truncate">{settings.arrow_model_path || "None"}</span>
                </div>
                <button
                  type="button"
                  disabled={busy}
                  onClick={onPickCustomArrow}
                  className="h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.24] text-xs text-[#F8FAFC] shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  Browse
                </button>
                {settings.arrow_model_path && (
                  <Tooltip side="top" content="Clear custom arrow model">
                    <button
                      type="button"
                      disabled={busy}
                      aria-label="Clear custom arrow model"
                      onClick={onClearCustomArrow}
                      className="w-8 h-8 rounded-lg border border-white/[0.1] bg-[#06080C] hover:border-[#FF3B5C]/55 hover:text-[#FF8FA3] text-[#94A3B8] shrink-0 cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
                  </Tooltip>
                )}
              </div>
            </div>
          </div>
        </section>

        {/* Storage Footprint */}
        {(() => {
          const hasExternalReady =
            hasExternalPresets ||
            presets.some(
              (p) => p.ready && (p.removable_bytes ?? 0) === 0 && !p.shared_only,
            );
          const presetsDisplay = hasLocalPresets
            ? hasExternalPresets
              ? `${formatBytes(presetsBytes)} (+${formatBytes(externalPresetsBytes)} outside app)`
              : formatBytes(presetsBytes)
            : hasExternalPresets
              ? `${formatBytes(externalPresetsBytes)} (outside app)`
              : hasExternalReady
                ? "Outside app folder"
                : formatBytes(0);
          const presetsTooltip =
            hasLocalPresets && (hasExternalPresets || hasExternalReady)
              ? "Saved chart models in this app folder (Fast, Best, and any local checkpoints; preserved when clearing cache) plus external models outside this app folder."
              : !hasLocalPresets && hasExternalReady
                ? "Fast / Best chart models loaded from outside this app folder (managed on disk; not deleted from here)."
                : "Saved chart models in this app folder (Fast, Best, and any local checkpoints; preserved when clearing cache).";
          const removeLocalTooltip = onlyLocalEncoders
            ? hasExternalReady
              ? "Delete downloaded audio encoders (beat tracker, stems) from this app folder without touching external presets."
              : "Delete downloaded audio encoders (beat tracker, stems) from this app folder to free disk space."
            : "Delete all downloaded models from this app folder to free disk space.";
          const totalTrackedBytes = presetsBytes + encodersBytes + cacheBytes;
          const presetsPct =
            totalTrackedBytes > 0 ? (presetsBytes / totalTrackedBytes) * 100 : 0;
          const encodersPct =
            totalTrackedBytes > 0 ? (encodersBytes / totalTrackedBytes) * 100 : 0;
          const cachePct =
            totalTrackedBytes > 0 ? (cacheBytes / totalTrackedBytes) * 100 : 0;
          return (
            <section className="rounded-2xl border border-white/[0.08] bg-[#0C1019] p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex flex-wrap items-center gap-5 text-xs sc-mono tabular-nums">
                <Tooltip side="top" content={presetsTooltip}>
                  <div className="inline-flex items-center gap-2">
                    {hasLocalPresets && (
                      <span
                        className="w-2 h-2 rounded-full bg-[#38BDF8] shrink-0"
                        aria-hidden="true"
                      />
                    )}
                    <span className="text-[#94A3B8]">Saved Models</span>
                    <span className="text-[#F8FAFC] font-semibold">
                      {presetsDisplay}
                    </span>
                  </div>
                </Tooltip>
                {hasLocalEncoders && (
                  <Tooltip
                    side="top"
                    content="Shared beat tracker, stem separator, and audio encoder models downloaded into this app folder (preserved when clearing cache)."
                  >
                    <div className="inline-flex items-center gap-2">
                      <span
                        className="w-2 h-2 rounded-full bg-[#10B981] shrink-0"
                        aria-hidden="true"
                      />
                      <span className="text-[#94A3B8]">Audio Encoders</span>
                      <span className="text-[#F8FAFC] font-semibold">
                        {formatBytes(encodersBytes)}
                      </span>
                    </div>
                  </Tooltip>
                )}
                <Tooltip
                  side="top"
                  content="Temporary song feature caches, previews, covers, and installer wheel cache (capped at 1 GB; safe to clear without deleting models)."
                >
                  <div className="inline-flex items-center gap-2">
                    {totalTrackedBytes > 0 && (
                      <span
                        className="w-2 h-2 rounded-full bg-[#94A3B8] shrink-0"
                        aria-hidden="true"
                      />
                    )}
                    <span className="text-[#94A3B8]">Cache</span>
                    <span className="text-[#F8FAFC] font-semibold">
                      {formatBytes(cacheBytes)}
                    </span>
                  </div>
                </Tooltip>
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
                      (activeConfirmRemoveScope !== null ? (
                        <div className="flex items-center gap-2">
                          <button
                            ref={cancelConfirmRef}
                            type="button"
                            onClick={() => {
                              restoreTriggerOnCancelRef.current = true;
                              setConfirmRemoveScope(null);
                            }}
                            className="h-8 px-3 rounded-lg text-xs text-[#94A3B8] hover:text-white inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                          >
                            Cancel
                          </button>
                          <button
                            type="button"
                            disabled={busy || anyDownloading}
                            onClick={() => {
                              const scopeToRemove = activeConfirmRemoveScope;
                              restoreTriggerOnCancelRef.current = false;
                              setConfirmRemoveScope(null);
                              onRemovePreset(scopeToRemove);
                            }}
                            className="h-8 px-3 rounded-lg border border-[#FF3B5C]/55 bg-[#FF3B5C]/15 text-xs font-semibold text-[#FF8FA3] hover:text-[#FECDD3] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                          >
                            {activeConfirmRemoveScope === "encoders"
                              ? "Confirm Remove Encoders"
                              : "Confirm Remove All"}
                          </button>
                        </div>
                      ) : (
                        <Tooltip side="top" content={removeLocalTooltip}>
                          <button
                            ref={removeAllBtnRef}
                            type="button"
                            disabled={busy || anyDownloading}
                            onClick={() => {
                              restoreTriggerOnCancelRef.current = false;
                              setConfirmClear(false);
                              setConfirmRemovePreset(null);
                              setConfirmRemoveScope(currentRemoveScope);
                            }}
                            className="h-8 px-3 rounded-lg border border-[#FF3B5C]/25 bg-[#FF3B5C]/[0.06] hover:border-[#FF3B5C]/60 hover:bg-[#FF3B5C]/14 text-xs font-medium text-[#FF8FA3] hover:text-[#FECDD3] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                          >
                            {onlyLocalEncoders ? "Remove Encoders" : "Remove Models"}
                          </button>
                        </Tooltip>
                      ))}

                    {hasLocalCache &&
                      (confirmClear ? (
                        <div className="flex items-center gap-2">
                          <button
                            ref={cancelConfirmRef}
                            type="button"
                            onClick={() => {
                              restoreTriggerOnCancelRef.current = true;
                              setConfirmClear(false);
                            }}
                            className="h-8 px-3 rounded-lg text-xs text-[#94A3B8] hover:text-white inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                          >
                            Cancel
                          </button>
                          <button
                            type="button"
                            disabled={busy}
                            onClick={() => {
                              restoreTriggerOnCancelRef.current = false;
                              setConfirmClear(false);
                              onClearCache();
                            }}
                            className="h-8 px-3 rounded-lg border border-[#FF3B5C]/55 bg-[#FF3B5C]/15 text-xs font-semibold text-[#FF8FA3] hover:text-[#FECDD3] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                          >
                            Confirm Clear
                          </button>
                        </div>
                      ) : (
                        <Tooltip
                          side="top"
                          content="Clear temporary song caches and previews without deleting downloaded models."
                        >
                          <button
                            ref={clearCacheBtnRef}
                            type="button"
                            disabled={busy}
                            onClick={() => {
                              restoreTriggerOnCancelRef.current = false;
                              setConfirmRemoveScope(null);
                              setConfirmRemovePreset(null);
                              setConfirmClear(true);
                            }}
                            className="h-8 px-3 rounded-lg border border-[#FF3B5C]/25 bg-[#FF3B5C]/[0.06] hover:border-[#FF3B5C]/60 hover:bg-[#FF3B5C]/14 text-xs font-medium text-[#FF8FA3] hover:text-[#FECDD3] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                          >
                            Clear Cache
                          </button>
                        </Tooltip>
                      ))}
                  </>
                )}
              </div>
              </div>

              {totalTrackedBytes > 0 && (
                <div className="space-y-1.5">
                  {hasExternalReady && (
                    <div className="text-xs text-[#94A3B8]">
                      Local app folder
                    </div>
                  )}
                  <div
                    data-storage-bar="true"
                    className="h-1.5 w-full rounded-full bg-white/[0.06] overflow-hidden flex"
                    aria-hidden="true"
                  >
                    {presetsBytes > 0 && (
                      <div
                        className="h-full bg-[#38BDF8] transition-all duration-200"
                        style={{ width: `${presetsPct}%` }}
                      />
                    )}
                    {encodersBytes > 0 && (
                      <div
                        className="h-full bg-[#10B981] transition-all duration-200"
                        style={{ width: `${encodersPct}%` }}
                      />
                    )}
                    {cacheBytes > 0 && (
                      <div
                        className="h-full bg-[#94A3B8]/70 transition-all duration-200"
                        style={{ width: `${cachePct}%` }}
                      />
                    )}
                  </div>
                </div>
              )}
            </section>
          );
        })()}
      </div>
    </main>
    </div>
  );
}
