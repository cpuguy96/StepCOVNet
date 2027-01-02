import { type RefObject, useId } from "react";
import { formatBytes } from "../api";
import type {
  AccelerationBackend,
  ModelDownloadEvent,
  PresetStatus,
  QualityPreset,
} from "../types";
import { Tooltip } from "./Tooltip";

const PRESET_SUMMARIES: Record<string, string> = {
  fast: "Builds charts faster with a smaller download.",
  champion: "Highest chart quality; takes longer to generate.",
};

export interface ModelsPresetsSectionProps {
  presets: PresetStatus[];
  download: ModelDownloadEvent | null;
  anyDownloading: boolean;
  anyPresetMissing: boolean;
  offlineEngineInstalled: boolean;
  canInstallOffline: boolean;
  accelRunning: boolean;
  busy: boolean;
  activeConfirmPreset: string | null;
  cancelConfirmRef: RefObject<HTMLButtonElement | null>;
  presetRemoveBtnRefs: RefObject<Record<string, HTMLButtonElement | null>>;
  onImportFolder: () => void;
  onDownloadPreset: (preset: QualityPreset) => void;
  onInstallOfflineEngine?: (
    backend: AccelerationBackend,
    downloadPreset?: "fast" | "champion",
  ) => void;
  onRequestRemovePreset: (preset: "fast" | "champion") => void;
  onCancelRemovePreset: () => void;
  onConfirmRemovePreset: (preset: "fast" | "champion") => void;
}

export function ModelsPresetsSection({
  presets,
  download,
  anyDownloading,
  anyPresetMissing,
  offlineEngineInstalled,
  canInstallOffline,
  accelRunning,
  busy,
  activeConfirmPreset,
  cancelConfirmRef,
  presetRemoveBtnRefs,
  onImportFolder,
  onDownloadPreset,
  onInstallOfflineEngine,
  onRequestRemovePreset,
  onCancelRemovePreset,
  onConfirmRemovePreset,
}: ModelsPresetsSectionProps) {
  const headingId = useId();

  return (
    <section aria-labelledby={headingId} className="space-y-2.5">
      <div className="flex items-center justify-between gap-2">
        <h2 id={headingId} className="text-xs font-medium text-[#94A3B8]">
          Presets
        </h2>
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
          const dlPct =
            download && Number.isFinite(download.progress)
              ? Math.max(0, Math.min(100, Math.round(download.progress * 100)))
              : 0;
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
            removablePreset !== null && activeConfirmPreset === removablePreset;
          const installWithModel =
            !offlineEngineInstalled &&
            canInstallOffline &&
            Boolean(onInstallOfflineEngine) &&
            (preset.key === "fast" || preset.key === "champion");
          const actionLabel = isDownloading
            ? "Downloading…"
            : installWithModel
              ? accelRunning
                ? "Installing Engine…"
                : `Install Engine + ${preset.label}`
              : canDownload
                ? "Download"
                : "Import Folder";
          const actionAriaLabel =
            !isDownloading && installWithModel && !accelRunning
              ? undefined
              : `${actionLabel} ${preset.label}`;

          return (
            <div
              key={preset.key}
              className="rounded-2xl border border-white/[0.08] bg-[#0C1019] p-4 flex flex-col gap-3 min-w-0"
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="min-w-0">
                  <h3 className="text-sm font-semibold text-[#F8FAFC] truncate">
                    {preset.label}
                  </h3>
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

              {isDownloading && download && (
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
              )}

              <div className="mt-auto pt-1">
                {isConfirmingRemove && removablePreset ? (
                  <div className="flex items-center justify-end gap-2">
                    <button
                      ref={cancelConfirmRef}
                      type="button"
                      aria-label={`Cancel removing ${preset.label} preset`}
                      onClick={onCancelRemovePreset}
                      className="h-8 px-3 rounded-lg text-xs text-[#94A3B8] hover:text-white inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      disabled={busy || anyDownloading}
                      aria-label={`Confirm Remove ${preset.label} preset`}
                      onClick={() => onConfirmRemovePreset(removablePreset)}
                      className="h-8 px-3 rounded-lg border border-[#FF3B5C]/55 bg-[#FF3B5C]/15 text-xs font-semibold text-[#FF8FA3] hover:text-[#FECDD3] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      Confirm Remove
                    </button>
                  </div>
                ) : preset.ready ? (
                  preset.shared_only ? (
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
                  ) : !hasRemovableFiles ? (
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
                  ) : (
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
                          aria-label={`Remove ${preset.label} preset`}
                          onClick={() => {
                            if (removablePreset) {
                              onRequestRemovePreset(removablePreset);
                            }
                          }}
                          className="h-8 px-3 rounded-lg border border-[#FF3B5C]/25 bg-[#FF3B5C]/[0.06] hover:border-[#FF3B5C]/60 hover:bg-[#FF3B5C]/14 text-xs font-medium text-[#FF8FA3] hover:text-[#FECDD3] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                        >
                          Remove
                        </button>
                      </Tooltip>
                    </div>
                  )
                ) : (
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={busy || isDownloading || accelRunning}
                      aria-busy={isDownloading || undefined}
                      aria-label={actionAriaLabel}
                      onClick={() => {
                        if (
                          installWithModel &&
                          onInstallOfflineEngine &&
                          (preset.key === "fast" || preset.key === "champion")
                        ) {
                          onInstallOfflineEngine("offline_cpu", preset.key);
                        } else if (canDownload) {
                          onDownloadPreset(preset.key);
                        } else {
                          onImportFolder();
                        }
                      }}
                      className="flex-1 h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.26] text-xs font-medium text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      {actionLabel}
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
                          aria-label={`Remove partial ${preset.label} files`}
                          onClick={() => {
                            if (removablePreset) {
                              onRequestRemovePreset(removablePreset);
                            }
                          }}
                          className="h-8 px-3 rounded-lg border border-[#FF3B5C]/25 bg-[#FF3B5C]/[0.06] hover:border-[#FF3B5C]/60 hover:bg-[#FF3B5C]/14 text-xs font-medium text-[#FF8FA3] hover:text-[#FECDD3] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                        >
                          Remove
                        </button>
                      </Tooltip>
                    )}
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
