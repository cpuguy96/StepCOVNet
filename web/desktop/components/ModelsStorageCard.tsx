import type { RefObject } from "react";
import { formatBytes } from "../api";
import { Tooltip } from "./Tooltip";

export interface ModelsStorageCardProps {
  presetsBytes: number;
  externalPresetsBytes: number;
  encodersBytes: number;
  cacheBytes: number;
  hasLocalModels: boolean;
  hasLocalPresets: boolean;
  hasExternalPresets: boolean;
  hasExternalReady: boolean;
  hasLocalEncoders: boolean;
  hasLocalCache: boolean;
  onlyLocalEncoders: boolean;
  currentRemoveScope: "encoders" | "all" | null;
  activeConfirmRemoveScope: "encoders" | "all" | null;
  activeConfirmClear: boolean;
  busy: boolean;
  anyDownloading: boolean;
  cancelConfirmRef: RefObject<HTMLButtonElement | null>;
  removeAllBtnRef: RefObject<HTMLButtonElement | null>;
  clearCacheBtnRef: RefObject<HTMLButtonElement | null>;
  onRequestRemoveScope: (scope: "encoders" | "all") => void;
  onCancelRemoveScope: () => void;
  onConfirmRemoveScope: (scope: "encoders" | "all") => void;
  onRequestClearCache: () => void;
  onCancelClearCache: () => void;
  onConfirmClearCache: () => void;
}

export function ModelsStorageCard({
  presetsBytes,
  externalPresetsBytes,
  encodersBytes,
  cacheBytes,
  hasLocalModels,
  hasLocalPresets,
  hasExternalPresets,
  hasExternalReady,
  hasLocalEncoders,
  hasLocalCache,
  onlyLocalEncoders,
  currentRemoveScope,
  activeConfirmRemoveScope,
  activeConfirmClear,
  busy,
  anyDownloading,
  cancelConfirmRef,
  removeAllBtnRef,
  clearCacheBtnRef,
  onRequestRemoveScope,
  onCancelRemoveScope,
  onConfirmRemoveScope,
  onRequestClearCache,
  onCancelClearCache,
  onConfirmClearCache,
}: ModelsStorageCardProps) {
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
    <section
      aria-label="Storage footprint"
      className="rounded-2xl border border-white/[0.08] bg-[#0C1019] p-4 space-y-3"
    >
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
                      aria-label={
                        activeConfirmRemoveScope === "encoders"
                          ? "Cancel removing encoders"
                          : "Cancel removing models"
                      }
                      onClick={onCancelRemoveScope}
                      className="h-8 px-3 rounded-lg text-xs text-[#94A3B8] hover:text-white inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      disabled={busy || anyDownloading}
                      onClick={() => onConfirmRemoveScope(activeConfirmRemoveScope)}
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
                        if (currentRemoveScope) {
                          onRequestRemoveScope(currentRemoveScope);
                        }
                      }}
                      className="h-8 px-3 rounded-lg border border-[#FF3B5C]/25 bg-[#FF3B5C]/[0.06] hover:border-[#FF3B5C]/60 hover:bg-[#FF3B5C]/14 text-xs font-medium text-[#FF8FA3] hover:text-[#FECDD3] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      {onlyLocalEncoders ? "Remove Encoders" : "Remove Models"}
                    </button>
                  </Tooltip>
                ))}

              {hasLocalCache &&
                (activeConfirmClear ? (
                  <div className="flex items-center gap-2">
                    <button
                      ref={cancelConfirmRef}
                      type="button"
                      aria-label="Cancel clearing cache"
                      onClick={onCancelClearCache}
                      className="h-8 px-3 rounded-lg text-xs text-[#94A3B8] hover:text-white inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={onConfirmClearCache}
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
                      onClick={onRequestClearCache}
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
            <div className="text-xs text-[#94A3B8]">Local app folder</div>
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
}
