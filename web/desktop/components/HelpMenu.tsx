import { useEffect, useRef } from "react";
import type { AppUpdateInfo } from "../types";
import { Tooltip } from "./Tooltip";

export interface HelpMenuProps {
  open: boolean;
  logsOpen?: boolean;
  updateInfo: AppUpdateInfo | null;
  checkingUpdate: boolean;
  onToggle: () => void;
  onClose: () => void;
  onStartTour: () => void;
  onToggleLogs?: () => void;
  onCheckUpdate: () => void;
  onOpenUpdate: (info: AppUpdateInfo) => void;
}

export function HelpMenu({
  open,
  logsOpen = false,
  updateInfo,
  checkingUpdate,
  onToggle,
  onClose,
  onStartTour,
  onToggleLogs,
  onCheckUpdate,
  onOpenUpdate,
}: HelpMenuProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open || typeof window === "undefined") return;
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
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
        containerRef.current?.querySelector<HTMLButtonElement>("button")?.focus();
        return;
      }
      if (
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey &&
        !e.shiftKey &&
        (e.key === "ArrowDown" ||
          e.key === "ArrowUp" ||
          e.key === "Home" ||
          e.key === "End")
      ) {
        const target = e.target as HTMLElement | null;
        const isEditable =
          target !== null &&
          (target.tagName === "INPUT" ||
            target.tagName === "TEXTAREA" ||
            target.tagName === "SELECT" ||
            target.isContentEditable);
        if (isEditable) return;
        if (
          target instanceof Node &&
          target !== document.body &&
          containerRef.current &&
          !containerRef.current.contains(target)
        ) {
          return;
        }
        const items = Array.from(
          containerRef.current?.querySelectorAll<HTMLButtonElement>(
            '[role="menuitem"]:not(:disabled)',
          ) ?? [],
        );
        if (items.length === 0) return;
        e.preventDefault();
        e.stopPropagation();
        const curIdx = items.indexOf(document.activeElement as HTMLButtonElement);
        let nextIdx = 0;
        if (e.key === "ArrowDown") {
          nextIdx = curIdx < 0 ? 0 : (curIdx + 1) % items.length;
        } else if (e.key === "ArrowUp") {
          nextIdx = curIdx <= 0 ? items.length - 1 : curIdx - 1;
        } else if (e.key === "End") {
          nextIdx = items.length - 1;
        }
        items[nextIdx]?.focus();
      }
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown, true);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown, true);
    };
  }, [open, onClose]);

  const updateSubtext = checkingUpdate
    ? "Checking…"
    : updateInfo?.update_available
      ? `v${updateInfo.latest_version} available`
      : updateInfo?.checked
        ? "Up to date"
        : "Check for new releases";

  return (
    <div
      ref={containerRef}
      className="relative shrink-0"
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
      <Tooltip side="bottom" disabled={open} content="Help, Tour, Logs & Updates">
        <button
          type="button"
          aria-label="Help and updates"
          aria-haspopup="menu"
          aria-expanded={open}
          onClick={onToggle}
          className={`w-8 h-8 rounded-lg border text-xs sc-mono font-semibold inline-flex items-center justify-center cursor-pointer shrink-0 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
            open
              ? "border-white/[0.14] bg-[#1E293B] text-[#F8FAFC]"
              : "border-transparent bg-transparent hover:bg-white/[0.06] text-[#CBD5E1] hover:text-[#F8FAFC]"
          }`}
        >
          ?
        </button>
      </Tooltip>

      {open && (
        <div
          role="menu"
          aria-label="Help menu"
          className="absolute right-0 mt-2 w-60 max-w-[calc(100vw-24px)] rounded-xl border border-white/[0.12] bg-[#0C1019]/98 backdrop-blur-md shadow-2xl py-1.5 z-50"
        >
          <button
            type="button"
            role="menuitem"
            onClick={() => {
              onClose();
              onStartTour();
            }}
            className="group w-full px-3 py-2 text-left hover:bg-white/[0.06] focus-visible:outline-none focus-visible:bg-white/[0.08] focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 flex items-start gap-2.5 cursor-pointer transition"
          >
            <svg
              width="14"
              height="14"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              aria-hidden="true"
              className="mt-0.5 text-[#94A3B8] group-hover:text-[#E2E8F0] group-focus-visible:text-[#E2E8F0] shrink-0 transition-colors"
            >
              <circle cx="12" cy="12" r="10" />
              <polygon points="10 8 16 12 10 16 10 8" />
            </svg>
            <div className="min-w-0">
              <div className="text-xs font-medium text-[#F8FAFC]">Quick Tour</div>
              <div className="text-xs text-[#94A3B8]">
                4-step walkthrough
              </div>
            </div>
          </button>

          {onToggleLogs && (
            <button
              type="button"
              role="menuitem"
              onClick={() => {
                onClose();
                onToggleLogs();
              }}
              className="group w-full px-3 py-2 text-left hover:bg-white/[0.06] focus-visible:outline-none focus-visible:bg-white/[0.08] focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 flex items-start gap-2.5 cursor-pointer transition"
            >
              <svg
                width="14"
                height="14"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                aria-hidden="true"
                className={`mt-0.5 shrink-0 transition-colors ${logsOpen ? "text-[#34D399]" : "text-[#94A3B8] group-hover:text-[#E2E8F0] group-focus-visible:text-[#E2E8F0]"}`}
              >
                <polyline points="4 17 10 11 4 5" />
                <line x1="12" y1="19" x2="20" y2="19" />
              </svg>
              <div className="min-w-0">
                <div className="text-xs font-medium text-[#F8FAFC]">
                  {logsOpen ? "Hide Console Logs" : "Console Logs"}
                </div>
                <div className="text-xs text-[#94A3B8]">
                  Live output &amp; diagnostics
                </div>
              </div>
            </button>
          )}

          <button
            type="button"
            role="menuitem"
            disabled={checkingUpdate}
            onClick={() => onCheckUpdate()}
            className="group w-full px-3 py-2 text-left hover:bg-white/[0.06] focus-visible:outline-none focus-visible:bg-white/[0.08] focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 disabled:opacity-60 disabled:cursor-wait flex items-start gap-2.5 cursor-pointer transition"
          >
            <svg
              width="14"
              height="14"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              aria-hidden="true"
              className={`mt-0.5 text-[#94A3B8] group-hover:text-[#E2E8F0] group-focus-visible:text-[#E2E8F0] shrink-0 transition-colors ${checkingUpdate ? "animate-spin" : ""}`}
            >
              <path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8" />
              <path d="M21 3v5h-5" />
            </svg>
            <div className="min-w-0">
              <div className="text-xs font-medium text-[#F8FAFC]">
                Check for Updates
              </div>
              <div
                className={`text-xs ${
                  updateInfo?.update_available
                    ? "text-[#7DD3FC]"
                    : updateInfo?.checked && !checkingUpdate
                      ? "text-[#34D399]"
                      : "text-[#94A3B8]"
                }`}
              >
                {updateSubtext}
              </div>
            </div>
          </button>

          {updateInfo?.update_available && (
            <button
              type="button"
              role="menuitem"
              onClick={() => {
                onClose();
                onOpenUpdate(updateInfo);
              }}
              className="w-full px-3 py-2 text-left hover:bg-white/[0.06] focus-visible:outline-none focus-visible:bg-white/[0.08] focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 flex items-center justify-between gap-2 cursor-pointer transition"
            >
              <span className="text-xs font-semibold text-[#7DD3FC]">
                Get v{updateInfo.latest_version}
              </span>
              <span className="text-xs text-[#94A3B8]">
                {updateInfo.channel === "msix" ? "Microsoft Store" : "Download"}
              </span>
            </button>
          )}

          {updateInfo?.current_version && (
            <div className="mt-1 pt-2 px-3 pb-1.5 border-t border-white/[0.08] flex items-center justify-between text-xs sc-mono text-[#94A3B8] tabular-nums">
              <span>StepCOVNet</span>
              <span>v{updateInfo.current_version}</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
