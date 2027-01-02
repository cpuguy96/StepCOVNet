import { useEffect, useMemo, useRef, useState } from "react";
import { copyTextWithFallback } from "../../src/lib/clipboard";
import type { ConsoleLogEntry } from "../types";
import { Tooltip } from "./Tooltip";

export type LogFilterMode = "all" | "warnings" | "errors";

export interface ConsoleLogsDrawerProps {
  open: boolean;
  entries: ConsoleLogEntry[];
  onClose: () => void;
  onClear: () => void;
  onCopySuccess: () => void;
}

export function formatLogTimestamp(tsSec: number): string {
  if (!Number.isFinite(tsSec) || tsSec <= 0) return "--:--:--";
  const d = new Date(tsSec * 1000);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  return `${hh}:${mm}:${ss}`;
}

export function filterConsoleEntries(
  entries: readonly ConsoleLogEntry[],
  mode: LogFilterMode,
  query: string,
): ConsoleLogEntry[] {
  const q = query.trim().toLowerCase();
  return entries.filter((entry) => {
    if (mode === "errors" && entry.level !== "error") return false;
    if (mode === "warnings" && entry.level === "info") return false;
    if (q && !entry.text.toLowerCase().includes(q)) return false;
    return true;
  });
}

const MODAL_OR_POPOVER_SELECTOR =
  '[aria-modal="true"], [role="dialog"], [role="menu"], [role="listbox"], [role="tooltip"], [data-controls-help-panel="true"]';
const HIGHER_ESCAPE_SURFACE_SELECTOR = `${MODAL_OR_POPOVER_SELECTOR}, [data-play-escape-active="true"]`;

function hasVisibleHigherEscapeSurface(target: EventTarget | null): boolean {
  if (typeof document === "undefined") return false;
  const isEditable =
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement ||
    target instanceof HTMLSelectElement ||
    (target instanceof HTMLElement && target.isContentEditable);
  const selector = isEditable
    ? MODAL_OR_POPOVER_SELECTOR
    : HIGHER_ESCAPE_SURFACE_SELECTOR;
  return Array.from(document.querySelectorAll(selector)).some(
    (el) => el.getClientRects().length > 0,
  );
}

export function ConsoleLogsDrawer({
  open,
  entries,
  onClose,
  onClear,
  onCopySuccess,
}: ConsoleLogsDrawerProps) {
  const [filterMode, setFilterMode] = useState<LogFilterMode>("all");
  const [query, setQuery] = useState("");
  const [pinnedToBottom, setPinnedToBottom] = useState(true);
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<number | null>(null);
  const openRef = useRef(open);
  openRef.current = open;
  const mountedRef = useRef(true);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const filterInputRef = useRef<HTMLInputElement | null>(null);
  const queryRef = useRef(query);
  queryRef.current = query;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
        copyTimerRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    if (!open) {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
        copyTimerRef.current = null;
      }
      setCopied(false);
    }
  }, [open]);

  const visibleEntries = useMemo(
    () => filterConsoleEntries(entries, filterMode, query),
    [entries, filterMode, query],
  );

  useEffect(() => {
    if (!open || !pinnedToBottom) return;
    const el = scrollRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [open, pinnedToBottom, visibleEntries]);

  useEffect(() => {
    if (!open || typeof window === "undefined") return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" || e.code === "Escape") {
        if (e.defaultPrevented || e.repeat || e.metaKey || e.ctrlKey || e.altKey) {
          return;
        }
        // Never dismiss the persistent console drawer behind a visible modal, menu, popover, tooltip, or active inline play surface.
        if (hasVisibleHigherEscapeSurface(e.target)) {
          return;
        }
        if (
          e.target === filterInputRef.current &&
          queryRef.current.length > 0
        ) {
          e.preventDefault();
          e.stopPropagation();
          setQuery("");
          return;
        }
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [open, onClose]);

  if (!open) return null;

  const handleCopy = async () => {
    const text = visibleEntries
      .map(
        (e) =>
          `[${formatLogTimestamp(e.ts)}] [${e.level.toUpperCase()}] ${e.text}`,
      )
      .join("\n");
    if (!text) return;
    const ok = await copyTextWithFallback(text);
    if (!ok || !mountedRef.current) return;
    onCopySuccess();
    if (!openRef.current) return;
    setCopied(true);
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
    }
    copyTimerRef.current = window.setTimeout(() => {
      copyTimerRef.current = null;
      if (mountedRef.current && openRef.current) {
        setCopied(false);
      }
    }, 1800);
  };

  return (
    <section
      id="console-logs-panel"
      role="region"
      aria-label="Console logs"
      className="h-[min(18rem,36vh)] min-h-[168px] shrink-0 border-t border-white/[0.1] bg-[#06080C] flex flex-col"
    >
      {/* Drawer Header */}
      <div className="px-3 sm:px-4 py-2 border-b border-white/[0.08] bg-[#0C1019] flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2.5 min-w-0">
          <span
            className="w-1.5 h-1.5 rounded-full bg-[#10B981] shrink-0"
            aria-hidden="true"
          />
          <span className="text-xs font-semibold text-[#F8FAFC]">
            Console Logs
          </span>
          <span className="text-xs sc-mono text-[#94A3B8] tabular-nums">
            {visibleEntries.length}
            {visibleEntries.length !== entries.length ? ` / ${entries.length}` : ""}{" "}
            {visibleEntries.length === 1 ? "line" : "lines"}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <div
            role="group"
            aria-label="Log severity filter"
            className="inline-flex items-center rounded-lg bg-[#06080C] p-0.5 border border-white/[0.08]"
          >
            {(
              [
                { id: "all", label: "All" },
                { id: "warnings", label: "Warn+" },
                { id: "errors", label: "Errors" },
              ] as const
            ).map((opt) => {
              const active = filterMode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={active}
                  onClick={() => setFilterMode(opt.id)}
                  className={`px-2 py-0.5 rounded-md text-xs cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                    active
                      ? "bg-[#1E293B] font-semibold text-[#F8FAFC]"
                      : "font-medium text-[#94A3B8] hover:text-[#F8FAFC]"
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>

          <div className="relative flex items-center">
            <input
              ref={filterInputRef}
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Filter logs"
              aria-label="Filter console logs"
              className="w-32 sm:w-44 h-7 pl-2.5 pr-7 rounded-lg bg-[#06080C] border border-white/[0.1] text-xs sc-mono text-[#E2E8F0] placeholder:text-[#94A3B8]/80 focus:border-[#38BDF8] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            />
            {query.length > 0 && (
              <button
                type="button"
                aria-label="Clear log filter"
                onClick={() => {
                  setQuery("");
                  filterInputRef.current?.focus({ preventScroll: true });
                }}
                className="absolute right-0.5 w-6 h-6 rounded text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.08] inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="11"
                  height="11"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.4"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <line x1="18" y1="6" x2="6" y2="18" />
                  <line x1="6" y1="6" x2="18" y2="18" />
                </svg>
              </button>
            )}
          </div>

          <Tooltip side="top" content="Copy visible log lines to clipboard.">
            <button
              type="button"
              disabled={visibleEntries.length === 0}
              aria-label={copied ? "Copied console logs" : "Copy console logs"}
              onClick={() => void handleCopy()}
              className={`h-7 min-w-[58px] px-2.5 rounded-lg border text-xs font-medium cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition inline-flex items-center justify-center focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                copied
                  ? "border-[#10B981]/50 bg-[#10B981]/10 text-[#34D399]"
                  : "border-white/[0.1] bg-[#131927] hover:border-white/[0.22] text-[#E2E8F0]"
              }`}
            >
              <span>{copied ? "Copied" : "Copy"}</span>
            </button>
          </Tooltip>
          <span
            className="sr-only"
            role="status"
            aria-live="polite"
            aria-atomic="true"
          >
            {copied ? "Copied logs to clipboard" : ""}
          </span>

          <Tooltip side="top" content="Clear buffered console output.">
            <button
              type="button"
              disabled={entries.length === 0}
              aria-label="Clear console logs"
              onClick={onClear}
              className="h-7 px-2.5 rounded-lg border border-white/[0.1] bg-[#131927] hover:border-white/[0.22] text-xs font-medium text-[#E2E8F0] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              Clear
            </button>
          </Tooltip>

          <Tooltip side="top" content="Close console logs (Esc).">
            <button
              type="button"
              aria-label="Close console logs"
              onClick={onClose}
              className="w-7 h-7 rounded-lg border border-white/[0.08] bg-[#06080C] hover:border-white/[0.22] text-[#94A3B8] hover:text-white inline-flex items-center justify-center cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
        </div>
      </div>

      {/* Live Stream Output */}
      <div className="relative flex-1 min-h-0">
        <div
          ref={scrollRef}
          aria-live="off"
          onScroll={(e) => {
            const el = e.currentTarget;
            const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight <= 24;
            setPinnedToBottom(atBottom);
          }}
          className="h-full overflow-y-auto sc-scroll px-3 sm:px-4 py-2 sc-mono text-xs leading-relaxed select-text"
        >
          {visibleEntries.length === 0 ? (
            <div className="h-full flex items-center justify-center text-[#94A3B8]">
              {entries.length === 0
                ? "No console output yet."
                : "No lines match the current filter."}
            </div>
          ) : (
            <div className="space-y-0.5">
              {visibleEntries.map((entry) => {
                const textColor =
                  entry.level === "error"
                    ? "text-[#FF8FA3]"
                    : entry.level === "warning"
                      ? "text-[#FBBF24]"
                      : entry.stream === "system"
                        ? "text-[#7DD3FC]"
                        : "text-[#CBD5E1]";
                return (
                  <div
                    key={entry.seq}
                    className="flex items-start gap-2.5 whitespace-pre-wrap break-words"
                  >
                    <span className="text-[#94A3B8] tabular-nums shrink-0 select-none">
                      {formatLogTimestamp(entry.ts)}
                    </span>
                    <span className={`min-w-0 flex-1 ${textColor}`}>
                      {entry.text}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {!pinnedToBottom && visibleEntries.length > 0 && (
          <button
            type="button"
            onClick={() => {
              setPinnedToBottom(true);
              const el = scrollRef.current;
              if (el) el.scrollTop = el.scrollHeight;
            }}
            className="absolute right-4 bottom-3 px-2.5 py-1 rounded-lg bg-[#131927] border border-[#38BDF8]/50 text-xs font-medium text-[#7DD3FC] shadow-lg cursor-pointer hover:bg-[#1E293B] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            Jump to latest
          </button>
        )}
      </div>
    </section>
  );
}
