import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  LazyChunkBoundary,
  createRetryableLazy,
} from "../../src/lib/retryableLazy";
import type { ChartPayload, PolishPayload } from "../types";
import { Tooltip } from "./Tooltip";

const lazyEditChartModal = createRetryableLazy(() =>
  import("./EditChartModal").then((m) => ({ default: m.EditChartModal })),
);
const EditChartModal = lazyEditChartModal.Component;

function EditChartLoadingFallback({ onCancel }: { onCancel: () => void }) {
  const cancelBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    cancelBtnRef.current?.focus({ preventScroll: true });
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) {
        return;
      }
      if (e.key === "Escape" || e.code === "Escape") {
        if (e.repeat) {
          return;
        }
        e.preventDefault();
        e.stopPropagation();
        onCancel();
        return;
      }
      if (e.key === "Tab") {
        e.preventDefault();
        cancelBtnRef.current?.focus({ preventScroll: true });
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [onCancel]);

  const content = (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Loading chart editor"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onCancel();
      }}
      className="fixed inset-0 z-[75] flex items-center justify-center p-3 sm:p-4 bg-[#03050A]/75 backdrop-blur-sm"
    >
      <div className="px-4 py-3 rounded-xl border border-white/[0.12] bg-[#0C1019] shadow-2xl flex items-center gap-3">
        <span
          role="status"
          aria-live="polite"
          aria-atomic="true"
          className="text-xs font-medium text-[#CBD5E1]"
        >
          Loading chart editor…
        </span>
        <button
          ref={cancelBtnRef}
          type="button"
          onClick={onCancel}
          className="h-7 px-2.5 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.26] text-xs font-medium text-[#E2E8F0] hover:text-[#F8FAFC] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          Cancel
        </button>
      </div>
    </div>
  );

  return typeof document !== "undefined"
    ? createPortal(content, document.body)
    : content;
}

export interface QuickPolishProps {
  chart: ChartPayload;
  busy: boolean;
  sidebar?: boolean;
  hideRegenerate?: boolean;
  onPolish: (payload: PolishPayload) => Promise<void>;
  onSaveChart: () => void;
  onOpenFolder: () => void;
  onExportZip: () => void;
  onRegenerate?: () => void;
}

export function QuickPolish({
  chart,
  busy,
  sidebar = false,
  hideRegenerate = sidebar,
  onPolish,
  onSaveChart,
  onOpenFolder,
  onExportZip,
  onRegenerate,
}: QuickPolishProps) {
  const isSaved = chart.saved !== false;
  const [editModalOpen, setEditModalOpen] = useState(false);
  const editBtnRef = useRef<HTMLButtonElement | null>(null);
  const prevEditOpenRef = useRef(false);

  const preloadEditModal = () => {
    if (busy) return;
    void lazyEditChartModal.load().catch(() => {});
  };

  const closeEditModal = useCallback(() => {
    setEditModalOpen(false);
  }, []);

  useEffect(() => {
    const wasOpen = prevEditOpenRef.current;
    prevEditOpenRef.current = editModalOpen;
    if (wasOpen && !editModalOpen) {
      const active =
        typeof document !== "undefined" ? document.activeElement : null;
      const editBtn = editBtnRef.current;
      if (
        (!active ||
          active === document.body ||
          active === document.documentElement) &&
        editBtn &&
        editBtn.isConnected &&
        !editBtn.disabled &&
        editBtn.closest("[inert]") === null &&
        editBtn.getAttribute("aria-disabled") !== "true" &&
        editBtn.getClientRects().length > 0
      ) {
        editBtn.focus({ preventScroll: true });
      }
    }
  }, [editModalOpen]);

  useEffect(() => {
    setEditModalOpen(false);
  }, [chart.id]);

  const showRegenerate = !hideRegenerate && typeof onRegenerate === "function";

  return (
    <>
      <div
        className={
          sidebar
            ? "w-full flex flex-col gap-2 min-w-0"
            : "w-full xl:w-[260px] shrink-0 flex flex-col sm:flex-row xl:flex-col justify-center gap-2 min-w-0"
        }
      >
        {/* Primary Export Row (cyan-outlined elevated Save so Play [Space] stays sole #2563EB CTA) */}
        <div className="flex flex-1 xl:flex-none items-center gap-2 min-w-0">
          {isSaved ? (
            <Tooltip
              side="top"
              className="flex flex-1 min-w-0"
              content="Open the saved song folder in your file explorer."
            >
              <button
                type="button"
                onClick={onOpenFolder}
                className="w-full h-9 px-3 rounded-xl border border-[#38BDF8]/50 bg-[#131927] hover:border-[#38BDF8] text-xs font-semibold text-[#F8FAFC] inline-flex items-center justify-center gap-1.5 cursor-pointer whitespace-nowrap transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="13"
                  height="13"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  aria-hidden="true"
                >
                  <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z" />
                </svg>
                <span>Open Folder</span>
              </button>
            </Tooltip>
          ) : (
            <Tooltip
              side="top"
              className="flex flex-1 min-w-0"
              content="Save playable song folder (.sm, audio, and artwork) to disk."
            >
              <button
                type="button"
                disabled={busy}
                aria-busy={busy || undefined}
                onClick={onSaveChart}
                className="w-full h-9 px-3 rounded-xl border border-[#38BDF8]/65 bg-[#38BDF8]/12 hover:bg-[#38BDF8]/20 hover:border-[#38BDF8] text-xs font-semibold text-[#F8FAFC] inline-flex items-center justify-center gap-1.5 cursor-pointer whitespace-nowrap disabled:opacity-50 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="13"
                  height="13"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.2"
                  aria-hidden="true"
                >
                  <path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z" />
                  <polyline points="17 21 17 13 7 13 7 21" />
                  <polyline points="7 3 7 8 15 8" />
                </svg>
                <span>Save…</span>
              </button>
            </Tooltip>
          )}

          <Tooltip
            side="top"
            className="flex shrink-0"
            content="Export a shareable .zip archive of this chart."
          >
            <button
              type="button"
              onClick={onExportZip}
              className="h-9 px-3.5 rounded-xl border border-white/[0.12] bg-[#131927] hover:border-white/[0.24] hover:text-[#F8FAFC] text-xs font-semibold text-[#E2E8F0] inline-flex items-center justify-center gap-1.5 cursor-pointer whitespace-nowrap transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              <svg
                width="13"
                height="13"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                aria-hidden="true"
              >
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="7 10 12 15 17 10" />
                <line x1="12" y1="15" x2="12" y2="3" />
              </svg>
              <span>.ZIP</span>
            </button>
          </Tooltip>
        </div>

        {/* Secondary Customize Row (Regenerate lives on the Generate tab in 2-pane sidebar) */}
        <div
          className={
            showRegenerate
              ? "grid grid-cols-2 flex-1 xl:flex-none gap-2 min-w-0"
              : "flex min-w-0"
          }
        >
          <Tooltip
            side={showRegenerate ? "top" : "right"}
            disabled={editModalOpen}
            className="flex flex-1 min-w-0"
            content="Edit song details, timing offset, preview clip, and cover, banner, or background art."
          >
            <button
              ref={editBtnRef}
              type="button"
              disabled={busy}
              onMouseEnter={preloadEditModal}
              onFocus={preloadEditModal}
              onClick={() => setEditModalOpen(true)}
              className="w-full h-9 px-3 rounded-xl border border-white/[0.1] bg-[#06080C] hover:border-white/[0.24] hover:text-[#F8FAFC] text-xs font-medium text-[#CBD5E1] inline-flex items-center justify-center gap-1.5 cursor-pointer whitespace-nowrap disabled:opacity-50 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              <svg
                width="12"
                height="12"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                aria-hidden="true"
              >
                <line x1="4" y1="21" x2="4" y2="14" />
                <line x1="4" y1="10" x2="4" y2="3" />
                <line x1="12" y1="21" x2="12" y2="12" />
                <line x1="12" y1="8" x2="12" y2="3" />
                <line x1="20" y1="21" x2="20" y2="16" />
                <line x1="20" y1="12" x2="20" y2="3" />
                <line x1="1" y1="14" x2="7" y2="14" />
                <line x1="9" y1="8" x2="15" y2="8" />
                <line x1="17" y1="16" x2="23" y2="16" />
              </svg>
              <span>Edit Info</span>
            </button>
          </Tooltip>

          {showRegenerate && (
            <Tooltip
              side="top"
              className="flex min-w-0"
              content="Generate a fresh chart for this track."
            >
              <button
                type="button"
                onClick={onRegenerate}
                className="w-full h-9 px-3 rounded-xl border border-white/[0.1] bg-[#06080C] hover:border-white/[0.24] hover:text-[#F8FAFC] text-xs font-medium text-[#CBD5E1] inline-flex items-center justify-center gap-1.5 cursor-pointer whitespace-nowrap transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="12"
                  height="12"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2"
                  aria-hidden="true"
                >
                  <polyline points="23 4 23 10 17 10" />
                  <path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10" />
                </svg>
                <span>Regenerate</span>
              </button>
            </Tooltip>
          )}
        </div>
      </div>

      {editModalOpen && (
        <LazyChunkBoundary
          resetKey={chart.id}
          label="chart editor"
          variant="fixed"
          onRetry={() => lazyEditChartModal.reset()}
          onDismiss={closeEditModal}
        >
          <Suspense
            fallback={<EditChartLoadingFallback onCancel={closeEditModal} />}
          >
            <EditChartModal
              open={true}
              chart={chart}
              busy={busy}
              onClose={closeEditModal}
              onSave={onPolish}
            />
          </Suspense>
        </LazyChunkBoundary>
      )}
    </>
  );
}
