import { useEffect, useId, useRef, useState } from "react";
import { formatHardwareLabel, formatVramUsage } from "../api";
import type {
  AccelerationEvent,
  DesktopSettings,
  ModelsOverview,
} from "../types";
import { Tooltip } from "./Tooltip";

export function formatLoadedPresetLabel(raw: string | null | undefined): string {
  if (!raw) return "";
  const base = raw.split("|")[0].trim().toLowerCase();
  if (base === "fast") return "Fast";
  if (base === "champion") return "Best";
  if (base === "default") return "Fallback";
  if (base === "custom") return "Custom";
  return base || "Custom";
}

export interface HardwareMenuProps {
  open: boolean;
  models: ModelsOverview | null;
  settings: DesktopSettings;
  acceleration: AccelerationEvent | null;
  busy: boolean;
  onToggle: () => void;
  onClose: () => void;
  onUnload: () => void;
  onToggleForceCpu: (next: boolean) => void;
  onEnableGpu: () => void;
  onOpenModels?: () => void;
}

export function HardwareMenu({
  open,
  models,
  settings,
  acceleration,
  busy,
  onToggle,
  onClose,
  onUnload,
  onToggleForceCpu,
  onEnableGpu,
  onOpenModels,
}: HardwareMenuProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);
  const cancelGpuBtnRef = useRef<HTMLButtonElement | null>(null);
  const enableGpuBtnRef = useRef<HTMLButtonElement | null>(null);
  const panelId = useId();
  const [confirmGpu, setConfirmGpu] = useState(false);
  const canInstallCuda = Boolean(models?.hardware?.can_install_cuda);
  const confirmGpuRef = useRef(false);
  confirmGpuRef.current = confirmGpu && canInstallCuda;
  const prevConfirmGpuRef = useRef(false);

  useEffect(() => {
    if (!canInstallCuda && confirmGpu) {
      setConfirmGpu(false);
    }
  }, [canInstallCuda, confirmGpu]);

  useEffect(() => {
    const prev = prevConfirmGpuRef.current;
    prevConfirmGpuRef.current = confirmGpu;
    if (!open || prev === confirmGpu) return;
    if (confirmGpu) {
      cancelGpuBtnRef.current?.focus({ preventScroll: true });
    } else if (enableGpuBtnRef.current && !enableGpuBtnRef.current.disabled) {
      enableGpuBtnRef.current.focus({ preventScroll: true });
    } else {
      panelRef.current?.focus({ preventScroll: true });
    }
  }, [confirmGpu, open]);

  useEffect(() => {
    if (!open) {
      setConfirmGpu(false);
      return;
    }
    if (typeof window === "undefined") return;
    const onPointerDown = (e: MouseEvent) => {
      if (
        containerRef.current &&
        e.target instanceof Node &&
        !containerRef.current.contains(e.target)
      ) {
        onClose();
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" || e.code === "Escape") {
        if (e.defaultPrevented || e.repeat || e.metaKey || e.ctrlKey || e.altKey) {
          return;
        }
        // Let an open tooltip (e.g. focused Unload Models button) dismiss first.
        if (
          typeof document !== "undefined" &&
          Array.from(document.querySelectorAll('[role="tooltip"]')).some(
            (el) => el.getClientRects().length > 0,
          )
        ) {
          return;
        }
        e.preventDefault();
        e.stopPropagation();
        if (confirmGpuRef.current) {
          setConfirmGpu(false);
          return;
        }
        onClose();
        triggerRef.current?.focus({ preventScroll: true });
      }
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown, true);
    };
  }, [open, onClose]);

  const hw = models?.hardware ?? null;
  const session = models?.session ?? null;
  const hwProbing = Boolean(hw?.probing);
  const offlineInstalled = hw?.offline_engine_installed !== false;
  const isOnlineMode = (settings.run_mode ?? (offlineInstalled ? "offline" : "online")) === "online";
  const accelRunning =
    acceleration !== null &&
    (acceleration.status === "running" || acceleration.status === "relaunching");
  const shortDevice = isOnlineMode
    ? "Online"
    : hwProbing
      ? "Detecting…"
      : !offlineInstalled
        ? "Offline Setup"
        : formatHardwareLabel(hw, { compact: true });
  const fullDevice = isOnlineMode
    ? formatHardwareLabel({ device_type: "online", device_name: "" })
    : hwProbing
      ? "Detecting hardware…"
      : !offlineInstalled
        ? "Offline Engine Not Installed"
        : hw
          ? formatHardwareLabel(hw, { compact: false })
          : "Hardware";
  const detectedGpuShort = hw?.nvidia_gpu_name
    ? hw.nvidia_gpu_name.replace(/^NVIDIA\s+/i, "")
    : null;
  const showVram =
    !isOnlineMode &&
    offlineInstalled &&
    hw?.device_type === "cuda" &&
    session?.vram_mb !== null &&
    session?.vram_mb !== undefined;
  const vramPct =
    showVram &&
    Number.isFinite(session?.vram_mb) &&
    Number.isFinite(session?.vram_total_mb) &&
    (session?.vram_total_mb ?? 0) > 0
      ? Math.min(100, Math.max(0, (session!.vram_mb! / session!.vram_total_mb!) * 100))
      : null;
  const vramPctRounded = vramPct !== null ? Math.round(vramPct) : null;
  const accelPct =
    acceleration && Number.isFinite(acceleration.progress)
      ? Math.max(0, Math.min(100, Math.round(acceleration.progress * 100)))
      : 0;
  const showForceCpu = Boolean(
    !isOnlineMode &&
      offlineInstalled &&
      (hw?.cuda_available || hw?.mps_available || settings.force_cpu),
  );
  const dotColor = accelRunning || hwProbing || isOnlineMode
    ? "#38BDF8"
    : !offlineInstalled
      ? "#F59E0B"
      : session?.warm_preset
        ? "#10B981"
        : "#64748B";
  const compactBadge = accelRunning
    ? "Setup…"
    : isOnlineMode
      ? "Online"
      : hwProbing
        ? "…"
        : !offlineInstalled
          ? "Setup"
          : hw?.device_type === "cuda"
            ? "CUDA"
            : hw?.device_type === "mps"
              ? "MPS"
              : "CPU";

  return (
    <div
      ref={containerRef}
      className="relative min-w-0"
      onBlur={(e) => {
        if (
          open &&
          e.relatedTarget instanceof Node &&
          !e.currentTarget.contains(e.relatedTarget)
        ) {
          onClose();
        }
      }}
    >
      <Tooltip
        side="bottom"
        disabled={open}
        className="inline-flex max-w-full min-w-0"
        content={
          accelRunning
            ? "Installing engine…"
            : isOnlineMode && offlineInstalled
              ? "Online mode · view hardware"
              : isOnlineMode
                ? "Online mode · offline setup"
                : !offlineInstalled
                  ? "Offline setup & hardware"
                  : session?.warm_preset
                    ? "Models loaded · memory & GPU"
                    : showForceCpu || hw?.can_install_cuda
                      ? "Hardware, GPU & memory"
                      : "Hardware & memory status"
        }
      >
        <button
          ref={triggerRef}
          type="button"
          aria-label="Hardware and memory controls"
          aria-haspopup="dialog"
          aria-expanded={open}
          aria-controls={open ? panelId : undefined}
          onClick={onToggle}
          className={`h-8 px-2 sm:px-2.5 rounded-lg border text-xs sc-mono inline-flex items-center gap-1.5 cursor-pointer max-w-full sm:max-w-[260px] overflow-hidden transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
            open
              ? "border-white/[0.14] bg-[#1E293B] text-[#F8FAFC]"
              : "border-transparent bg-transparent hover:bg-white/[0.06] text-[#CBD5E1] hover:text-[#F8FAFC]"
          }`}
        >
          <span
            className={`w-1.5 h-1.5 rounded-full shrink-0 ${accelRunning ? "animate-pulse" : ""}`}
            style={{ backgroundColor: dotColor }}
            aria-hidden="true"
          />
          <span className="hidden md:inline truncate">
            {accelRunning ? "Installing…" : shortDevice}
          </span>
          <span className="inline md:hidden truncate">
            {compactBadge}
          </span>
          <svg
            width="11"
            height="11"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.2"
            aria-hidden="true"
            className={`hidden sm:block shrink-0 text-[#94A3B8] transition-transform ${open ? "rotate-180 text-[#F8FAFC]" : ""}`}
          >
            <polyline points="6 9 12 15 18 9" />
          </svg>
        </button>
      </Tooltip>

      {open && (
        <div
          ref={panelRef}
          id={panelId}
          tabIndex={-1}
          role="dialog"
          aria-label="Hardware and memory"
          className="fixed right-3 top-14 sm:absolute sm:top-auto sm:right-0 sm:mt-2 w-80 max-w-[calc(100vw-24px)] rounded-xl border border-white/[0.12] bg-[#0C1019]/98 backdrop-blur-md shadow-2xl p-3.5 z-50 space-y-3 focus:outline-none"
        >
          {/* Device summary */}
          <div className="space-y-1">
            <div className="flex items-center gap-2 min-w-0">
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${accelRunning ? "animate-pulse" : ""}`}
                style={{ backgroundColor: dotColor }}
                aria-hidden="true"
              />
              <span className="text-xs font-semibold text-[#F8FAFC] truncate">
                {fullDevice}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-x-2.5 gap-y-0.5 text-xs sc-mono text-[#94A3B8] tabular-nums pl-4">
              {isOnlineMode ? (
                <>
                  <span>Online · Fast</span>
                  <span>
                    {offlineInstalled ? "Offline ready" : "Offline not installed"}
                  </span>
                </>
              ) : !offlineInstalled ? (
                <span>Download the offline engine in Models</span>
              ) : (
                <>
                  <span>{hwProbing ? "Detecting…" : "Local engine"}</span>
                  <span>
                    {session?.warm_preset
                      ? `Loaded: ${formatLoadedPresetLabel(session.warm_preset)}`
                      : "Idle"}
                  </span>
                </>
              )}
            </div>
            {detectedGpuShort && !hw?.cuda_available && (
              <div className="text-xs sc-mono text-[#7DD3FC] pl-4">
                GPU available: {detectedGpuShort}
              </div>
            )}
          </div>

          {/* VRAM usage */}
          {showVram && (
            <div className="rounded-lg border border-white/[0.08] bg-[#06080C] px-3 py-2 space-y-1.5">
              <div className="flex items-center justify-between text-xs sc-mono tabular-nums">
                <span className="text-[#94A3B8]">VRAM</span>
                <span className="text-[#F8FAFC] font-medium">
                  {formatVramUsage(session!.vram_mb!, session?.vram_total_mb)}
                </span>
              </div>
              {vramPct !== null && vramPctRounded !== null && (
                <div
                  role="progressbar"
                  aria-label="GPU memory usage"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={vramPctRounded}
                  aria-valuetext={`${vramPctRounded}%`}
                  className="h-1 rounded-full bg-white/[0.08] overflow-hidden"
                >
                  <div
                    className="h-full rounded-full transition-all duration-200"
                    style={{
                      width: `${vramPct}%`,
                      backgroundColor: session?.warm_preset ? "#10B981" : "#38BDF8",
                    }}
                  />
                </div>
              )}
            </div>
          )}

          {/* Acceleration install progress */}
          {acceleration && (
            <div className="space-y-1.5">
              {accelRunning && (
                <div
                  role="progressbar"
                  aria-label="GPU acceleration install progress"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={accelPct}
                  aria-valuetext={`${accelPct}%`}
                  className="h-1.5 rounded-full bg-white/[0.08] overflow-hidden"
                >
                  <div
                    className="h-full bg-[#38BDF8] rounded-full transition-all duration-200 animate-pulse"
                    style={{
                      width: `${Math.max(15, accelPct)}%`,
                    }}
                  />
                </div>
              )}
              <div
                key={acceleration.status === "error" ? "error" : "status"}
                role={acceleration.status === "error" ? "alert" : "status"}
                aria-live={acceleration.status === "error" ? undefined : "polite"}
                aria-atomic="true"
                className={`text-xs sc-mono ${
                  acceleration.status === "error"
                    ? "text-[#FF8FA3]"
                    : acceleration.status === "done"
                      ? "text-[#34D399]"
                      : "text-[#94A3B8]"
                }`}
              >
                {acceleration.error || acceleration.message}
              </div>
            </div>
          )}

          {/* Controls */}
          <div className="border-t border-white/[0.08] pt-3 space-y-2.5">
            {!offlineInstalled && onOpenModels && (
              <button
                type="button"
                disabled={busy || accelRunning}
                onClick={() => {
                  onClose();
                  onOpenModels();
                }}
                className="w-full h-8 px-3 rounded-lg border border-white/[0.14] bg-[#131927] hover:border-white/[0.28] hover:bg-white/[0.06] text-xs font-semibold text-[#F8FAFC] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                Download for Offline Use
              </button>
            )}

            {hw?.can_install_cuda &&
              (confirmGpu ? (
                <div className="flex items-center justify-end gap-2">
                  <button
                    ref={cancelGpuBtnRef}
                    type="button"
                    onClick={() => setConfirmGpu(false)}
                    className="h-8 px-2.5 rounded-lg text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
                    className="btn-accent h-8 px-3 rounded-lg text-xs font-semibold cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed inline-flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0C1019]"
                  >
                    Install CUDA (~2.5 GB)
                  </button>
                </div>
              ) : (
                <button
                  ref={enableGpuBtnRef}
                  type="button"
                  disabled={busy || accelRunning}
                  aria-busy={accelRunning || undefined}
                  onClick={() => setConfirmGpu(true)}
                  className="w-full h-8 px-3 rounded-lg border border-white/[0.14] bg-[#131927] hover:border-white/[0.28] hover:bg-white/[0.06] text-xs font-semibold text-[#F8FAFC] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  {accelRunning ? "Installing GPU…" : "Enable GPU"}
                </button>
              ))}

            {showForceCpu && (
              <label
                className={`flex items-center justify-between gap-3 px-2.5 py-2 rounded-lg border border-white/[0.08] bg-[#06080C] select-none transition ${
                  busy ? "opacity-50 cursor-not-allowed" : "cursor-pointer hover:border-white/[0.16]"
                }`}
              >
                <div className="min-w-0">
                  <div className="text-xs font-medium text-[#E2E8F0]">Force CPU</div>
                  <div className="text-xs text-[#94A3B8]">
                    {busy ? "Locked while busy" : "Run chart generation on CPU"}
                  </div>
                </div>
                <span className="relative inline-flex shrink-0 items-center">
                  <input
                    type="checkbox"
                    role="switch"
                    disabled={busy}
                    checked={settings.force_cpu}
                    onChange={(e) => onToggleForceCpu(e.target.checked)}
                    className="peer sr-only"
                  />
                  <span
                    aria-hidden="true"
                    className={`w-9 h-5 rounded-full border transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-[#38BDF8]/70 peer-focus-visible:ring-offset-1 peer-focus-visible:ring-offset-[#06080C] ${
                      settings.force_cpu
                        ? "bg-[#2563EB] border-[#2563EB]"
                        : "bg-[#131927] border-white/[0.14]"
                    }`}
                  />
                  <span
                    aria-hidden="true"
                    className={`pointer-events-none absolute left-0.5 w-4 h-4 rounded-full bg-[#F8FAFC] shadow-sm transition-transform ${
                      settings.force_cpu ? "translate-x-4" : "translate-x-0"
                    }`}
                  />
                </span>
              </label>
            )}

            {offlineInstalled &&
              (session?.warm_preset ? (
                <Tooltip
                  side="top"
                  className="block"
                  content="Frees GPU and RAM memory without deleting any downloaded models."
                >
                  <button
                    type="button"
                    disabled={busy}
                    onClick={onUnload}
                    className="w-full h-8 px-3 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.25] text-xs font-medium text-[#E2E8F0] hover:text-[#F8FAFC] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed inline-flex items-center justify-center transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    Unload Models
                  </button>
                </Tooltip>
              ) : (
                <div className="text-xs text-[#94A3B8] text-center py-0.5">
                  No models loaded in memory
                </div>
              ))}
          </div>
        </div>
      )}
    </div>
  );
}
