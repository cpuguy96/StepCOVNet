import { useEffect, useId, useRef, useState } from "react";
import type {
  AccelerationBackend,
  AccelerationEvent,
  DesktopSettings,
  ModelDownloadEvent,
  ModelsOverview,
  QualityPreset,
} from "../types";
import { formatLoadedPresetLabel } from "./HardwareMenu";
import { ModelsEngineCard } from "./ModelsEngineCard";
import { ModelsPresetsSection } from "./ModelsPresetsSection";
import { ModelsStorageCard } from "./ModelsStorageCard";
import { Tooltip } from "./Tooltip";

export { formatLoadedPresetLabel };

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
  const customHeadingId = useId();
  const [confirmClear, setConfirmClear] = useState(false);
  const [confirmRemoveScope, setConfirmRemoveScope] = useState<
    "encoders" | "all" | null
  >(null);
  const [confirmRemovePreset, setConfirmRemovePreset] = useState<string | null>(
    null,
  );
  const cancelConfirmRef = useRef<HTMLButtonElement | null>(null);
  const presetRemoveBtnRefs = useRef<Record<string, HTMLButtonElement | null>>(
    {},
  );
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
    (acceleration.status === "running" ||
      acceleration.status === "relaunching");
  const accelCpuRunning =
    accelRunning && acceleration?.backend === "offline_cpu";
  const accelCudaRunning =
    accelRunning && acceleration?.backend === "offline_cuda";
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
  const hasExternalReady =
    hasExternalPresets ||
    presets.some(
      (p) => p.ready && (p.removable_bytes ?? 0) === 0 && !p.shared_only,
    );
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
  const activeConfirmClear =
    confirmClear &&
    hasLocalCache &&
    activeConfirmPreset === null &&
    activeConfirmRemoveScope === null;
  const activeConfirmKey: string | null = activeConfirmPreset
    ? `preset:${activeConfirmPreset}`
    : activeConfirmRemoveScope !== null
      ? `remove-${activeConfirmRemoveScope}`
      : activeConfirmClear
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
      cancelConfirmRef.current?.focus({ preventScroll: true });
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
      if (target && target.isConnected && !target.disabled) {
        target.focus({ preventScroll: true });
      }
      return;
    }
    restoreTriggerOnCancelRef.current = false;
  }, [activeConfirmKey]);

  useEffect(() => {
    if (!activeConfirmKey || typeof window === "undefined") return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" || e.code === "Escape") {
        if (
          e.defaultPrevented ||
          e.repeat ||
          e.metaKey ||
          e.ctrlKey ||
          e.altKey
        ) {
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

  const handleRequestRemovePreset = (preset: "fast" | "champion") => {
    restoreTriggerOnCancelRef.current = false;
    setConfirmRemoveScope(null);
    setConfirmClear(false);
    setConfirmRemovePreset(preset);
  };

  const handleCancelRemovePreset = () => {
    restoreTriggerOnCancelRef.current = true;
    setConfirmRemovePreset(null);
  };

  const handleConfirmRemovePreset = (preset: "fast" | "champion") => {
    restoreTriggerOnCancelRef.current = false;
    setConfirmRemovePreset(null);
    onRemovePreset(preset);
  };

  const handleRequestRemoveScope = (scope: "encoders" | "all") => {
    restoreTriggerOnCancelRef.current = false;
    setConfirmClear(false);
    setConfirmRemovePreset(null);
    setConfirmRemoveScope(scope);
  };

  const handleCancelRemoveScope = () => {
    restoreTriggerOnCancelRef.current = true;
    setConfirmRemoveScope(null);
  };

  const handleConfirmRemoveScope = (scope: "encoders" | "all") => {
    restoreTriggerOnCancelRef.current = false;
    setConfirmRemoveScope(null);
    onRemovePreset(scope);
  };

  const handleRequestClearCache = () => {
    restoreTriggerOnCancelRef.current = false;
    setConfirmRemoveScope(null);
    setConfirmRemovePreset(null);
    setConfirmClear(true);
  };

  const handleCancelClearCache = () => {
    restoreTriggerOnCancelRef.current = true;
    setConfirmClear(false);
  };

  const handleConfirmClearCache = () => {
    restoreTriggerOnCancelRef.current = false;
    setConfirmClear(false);
    onClearCache();
  };

  return (
    <div
      role="tabpanel"
      id="workspace-panel-models"
      aria-labelledby="workspace-tab-models"
      className="flex-1 min-h-0 flex flex-col overflow-hidden"
    >
      <main className="flex-1 min-h-0 overflow-y-auto sc-scroll p-4 lg:p-6">
        <h1 className="sr-only">Models</h1>
        <div className="max-w-4xl mx-auto space-y-5">
          <ModelsEngineCard
            offlineEngineInstalled={offlineEngineInstalled}
            canInstallOffline={canInstallOffline}
            nvidiaGpuName={hw?.nvidia_gpu_name}
            acceleration={acceleration}
            accelRunning={accelRunning}
            accelCpuRunning={accelCpuRunning}
            accelCudaRunning={accelCudaRunning}
            busy={busy}
            onInstallOfflineEngine={onInstallOfflineEngine}
          />

          <ModelsPresetsSection
            presets={presets}
            download={download}
            anyDownloading={anyDownloading}
            anyPresetMissing={anyPresetMissing}
            offlineEngineInstalled={offlineEngineInstalled}
            canInstallOffline={canInstallOffline}
            accelRunning={accelRunning}
            busy={busy}
            activeConfirmPreset={activeConfirmPreset}
            cancelConfirmRef={cancelConfirmRef}
            presetRemoveBtnRefs={presetRemoveBtnRefs}
            onImportFolder={onImportFolder}
            onDownloadPreset={onDownloadPreset}
            onInstallOfflineEngine={onInstallOfflineEngine}
            onRequestRemovePreset={handleRequestRemovePreset}
            onCancelRemovePreset={handleCancelRemovePreset}
            onConfirmRemovePreset={handleConfirmRemovePreset}
          />

          {/* Custom Checkpoints */}
          <section
            aria-labelledby={customHeadingId}
            className="rounded-2xl border border-white/[0.08] bg-[#0C1019] p-4 space-y-3"
          >
            <h2
              id={customHeadingId}
              className="text-xs font-medium text-[#94A3B8]"
            >
              Custom Models
            </h2>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <div className="space-y-1 min-w-0">
                <div className="text-xs text-[#94A3B8]">Onset (.pt)</div>
                <div className="flex items-center gap-1.5">
                  <div
                    title={settings.onset_model_path || undefined}
                    className="flex-1 min-w-0 h-8 px-2.5 rounded-lg bg-[#06080C] border border-white/[0.1] text-xs sc-mono text-[#CBD5E1] flex items-center truncate"
                  >
                    <span className="truncate">
                      {settings.onset_model_path || "None"}
                    </span>
                  </div>
                  <button
                    type="button"
                    disabled={busy}
                    aria-label="Browse custom onset model"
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
                    <span className="truncate">
                      {settings.arrow_model_path || "None"}
                    </span>
                  </div>
                  <button
                    type="button"
                    disabled={busy}
                    aria-label="Browse custom arrow model"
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

          <ModelsStorageCard
            presetsBytes={presetsBytes}
            externalPresetsBytes={externalPresetsBytes}
            encodersBytes={encodersBytes}
            cacheBytes={cacheBytes}
            hasLocalModels={hasLocalModels}
            hasLocalPresets={hasLocalPresets}
            hasExternalPresets={hasExternalPresets}
            hasExternalReady={hasExternalReady}
            hasLocalEncoders={hasLocalEncoders}
            hasLocalCache={hasLocalCache}
            onlyLocalEncoders={onlyLocalEncoders}
            currentRemoveScope={currentRemoveScope}
            activeConfirmRemoveScope={activeConfirmRemoveScope}
            activeConfirmClear={activeConfirmClear}
            busy={busy}
            anyDownloading={anyDownloading}
            cancelConfirmRef={cancelConfirmRef}
            removeAllBtnRef={removeAllBtnRef}
            clearCacheBtnRef={clearCacheBtnRef}
            onRequestRemoveScope={handleRequestRemoveScope}
            onCancelRemoveScope={handleCancelRemoveScope}
            onConfirmRemoveScope={handleConfirmRemoveScope}
            onRequestClearCache={handleRequestClearCache}
            onCancelClearCache={handleCancelClearCache}
            onConfirmClearCache={handleConfirmClearCache}
          />
        </div>
      </main>
    </div>
  );
}
