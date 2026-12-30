import { useEffect, useRef } from "react";
import { withTokenQuery } from "../api";
import type { ChartPayload } from "../types";
import { Tooltip } from "./Tooltip";

export interface RecentChartsMenuProps {
  open: boolean;
  recent: readonly ChartPayload[];
  activeChartId: string | null;
  disabled: boolean;
  onToggle: () => void;
  onClose: () => void;
  onSelect: (chart: ChartPayload) => void;
  onRemove?: (chartId: string) => void;
  onClear?: () => void;
}

export function RecentChartsMenu({
  open,
  recent,
  activeChartId,
  disabled,
  onToggle,
  onClose,
  onSelect,
  onRemove,
  onClear,
}: RecentChartsMenuProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open || typeof document === "undefined") return;
    const onMouseDown = (e: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(e.target as Node)
      ) {
        onClose();
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
        containerRef.current?.querySelector<HTMLButtonElement>("button")?.focus();
      }
    };
    document.addEventListener("mousedown", onMouseDown);
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      document.removeEventListener("mousedown", onMouseDown);
      window.removeEventListener("keydown", onKeyDown, true);
    };
  }, [open, onClose]);

  useEffect(() => {
    if ((disabled || recent.length === 0) && open) {
      onClose();
    }
  }, [disabled, recent.length, open, onClose]);

  if (recent.length === 0) return null;

  return (
    <div ref={containerRef} className="inline-flex">
      <button
        type="button"
        disabled={disabled}
        aria-haspopup="dialog"
        aria-expanded={open}
        aria-label="Recent charts"
        onClick={onToggle}
        className={`h-7 px-2 rounded-lg border text-xs font-medium inline-flex items-center gap-1 cursor-pointer disabled:pointer-events-none transition ${
          open
            ? "border-white/[0.14] bg-[#1E293B] text-[#F8FAFC]"
            : "border-transparent bg-transparent hover:bg-white/[0.06] text-[#94A3B8] hover:text-[#F8FAFC]"
        }`}
      >
        <span>Recent</span>
        <svg
          width="11"
          height="11"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.2"
          aria-hidden="true"
          className={`text-[#94A3B8] transition-transform ${open ? "rotate-180 text-[#F8FAFC]" : ""}`}
        >
          <polyline points="6 9 12 15 18 9" />
        </svg>
      </button>

      {open && (
        <div
          role="dialog"
          aria-label="Recent charts"
          className="absolute left-0 right-0 top-full mt-1.5 z-40 rounded-xl border border-white/[0.14] bg-[#0C1019]/98 backdrop-blur-md shadow-2xl overflow-hidden"
        >
          <div className="px-3 py-2 border-b border-white/[0.08] flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-[#94A3B8]">
              Recent Charts ({recent.length})
            </span>
            {onClear && (
              <Tooltip
                side="top"
                content="Clear recent history (keeps all saved chart files on disk)."
              >
                <button
                  type="button"
                  onClick={() => {
                    onClear();
                    onClose();
                  }}
                  className="text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer transition"
                >
                  Clear
                </button>
              </Tooltip>
            )}
          </div>

          <div className="max-h-72 overflow-y-auto sc-scroll p-1.5 space-y-1">
            {recent.map((item) => {
              const isActive = activeChartId === item.id;
              return (
                <div
                  key={item.id}
                  className={`rounded-lg border flex items-center min-w-0 transition ${
                    isActive
                      ? "border-[#38BDF8]/45 bg-[#131927]"
                      : "border-transparent hover:border-white/[0.08] hover:bg-white/[0.04]"
                  }`}
                >
                  <button
                    type="button"
                    onClick={() => {
                      onSelect(item);
                      onClose();
                    }}
                    className="flex-1 min-w-0 p-1.5 flex items-center gap-2 text-left cursor-pointer"
                  >
                    {item.cover_url ? (
                      <img
                        src={withTokenQuery(item.cover_url)}
                        alt=""
                        className="w-8 h-8 rounded-md object-cover border border-white/[0.08] shrink-0"
                      />
                    ) : (
                      <div className="w-8 h-8 rounded-md bg-[#06080C] border border-white/[0.08] shrink-0 flex items-center justify-center text-xs sc-mono text-[#38BDF8]">
                        {Math.round(item.bpm)}
                      </div>
                    )}
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span className="text-xs font-medium text-[#F8FAFC] truncate">
                          {item.title}
                        </span>
                        {isActive && (
                          <span
                            className="w-1.5 h-1.5 rounded-full bg-[#38BDF8] shrink-0"
                            aria-hidden="true"
                          />
                        )}
                      </div>
                      <div className="flex items-center gap-1.5 min-w-0">
                        <span className="text-xs sc-mono text-[#94A3B8] truncate">
                          {Math.round(item.bpm)} BPM
                        </span>
                        {item.saved === false && (
                          <span className="px-1.5 py-0.5 rounded bg-[#F59E0B]/12 border border-[#F59E0B]/30 text-xs sc-mono text-[#FBBF24] leading-none shrink-0">
                            Unsaved
                          </span>
                        )}
                      </div>
                    </div>
                  </button>

                  {onRemove && (
                    <Tooltip
                      side="left"
                      content="Remove from Recent (keeps files on disk)."
                    >
                      <button
                        type="button"
                        aria-label={`Remove ${item.title} from recent`}
                        onClick={() => onRemove(item.id)}
                        className="mr-1.5 w-6 h-6 rounded-md text-xs text-[#94A3B8] hover:text-[#FF6B84] hover:bg-[#FF3B5C]/10 inline-flex items-center justify-center shrink-0 cursor-pointer transition"
                      >
                        ×
                      </button>
                    </Tooltip>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
