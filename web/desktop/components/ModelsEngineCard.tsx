import { useId } from "react";
import type { AccelerationBackend, AccelerationEvent } from "../types";

export interface ModelsEngineCardProps {
  offlineEngineInstalled: boolean;
  canInstallOffline: boolean;
  nvidiaGpuName: string | null | undefined;
  acceleration: AccelerationEvent | null;
  accelRunning: boolean;
  accelCpuRunning: boolean;
  accelCudaRunning: boolean;
  busy: boolean;
  onInstallOfflineEngine?: (
    backend: AccelerationBackend,
    downloadPreset?: "fast" | "champion",
  ) => void;
}

export function ModelsEngineCard({
  offlineEngineInstalled,
  canInstallOffline,
  nvidiaGpuName,
  acceleration,
  accelRunning,
  accelCpuRunning,
  accelCudaRunning,
  busy,
  onInstallOfflineEngine,
}: ModelsEngineCardProps) {
  const headingId = useId();
  const accelPct =
    acceleration && Number.isFinite(acceleration.progress)
      ? Math.max(0, Math.min(100, Math.round(acceleration.progress * 100)))
      : 0;

  return (
    <section
      aria-labelledby={headingId}
      className="rounded-2xl border border-white/[0.08] bg-[#0C1019] p-4 space-y-3"
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex-1 min-w-0 space-y-0.5">
          <h2 id={headingId} className="text-sm font-semibold text-[#F8FAFC]">
            Offline AI Engine
          </h2>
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

      {accelRunning && acceleration && (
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
      )}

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
              {nvidiaGpuName && (
                <button
                  type="button"
                  disabled={busy || accelRunning}
                  aria-busy={accelCudaRunning || undefined}
                  onClick={() => onInstallOfflineEngine("offline_cuda")}
                  className="h-8 px-3.5 rounded-lg border border-white/[0.16] bg-[#131927] hover:border-white/[0.3] text-xs font-semibold text-[#F8FAFC] cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  {accelCudaRunning
                    ? "Installing GPU Engine…"
                    : `Install with NVIDIA GPU (${nvidiaGpuName.replace(/^NVIDIA\s+/i, "")})`}
                </button>
              )}
            </>
          ) : (
            <p className="text-xs text-[#94A3B8]">
              Install the{" "}
              <code className="sc-mono text-[#CBD5E1]">stepcovnet[desktop]</code>{" "}
              extra in this Python environment to enable offline mode.
            </p>
          )}
        </div>
      )}
    </section>
  );
}
