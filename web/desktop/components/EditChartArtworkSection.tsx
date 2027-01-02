import { useId } from "react";
import { basename, withTokenQuery } from "../api";
import { Tooltip } from "./Tooltip";

export type ArtSlotKey = "cover" | "banner" | "bg";

export interface ArtSlotState {
  stagedPath: string | null;
  previewUrl: string | null;
  cleared: boolean;
}

export const EMPTY_ART: ArtSlotState = {
  stagedPath: null,
  previewUrl: null,
  cleared: false,
};

export interface ArtSlotConfig {
  key: ArtSlotKey;
  label: string;
  hint: string;
  dialogTitle: string;
  currentUrl: string | null;
  state: ArtSlotState;
  thumbClass: string;
}

export interface EditChartArtworkSectionProps {
  artSlots: readonly ArtSlotConfig[];
  hasSongDir: boolean;
  busy: boolean;
  onPickSlot: (slotKey: ArtSlotKey, dialogTitle: string) => void;
  onResetSlot: (slotKey: ArtSlotKey, next: ArtSlotState) => void;
}

export function EditChartArtworkSection({
  artSlots,
  hasSongDir,
  busy,
  onPickSlot,
  onResetSlot,
}: EditChartArtworkSectionProps) {
  const artworkHeadingId = useId();

  return (
    <section aria-labelledby={artworkHeadingId} className="space-y-2">
      <div className="flex items-center justify-between gap-2">
        <h3
          id={artworkHeadingId}
          className="text-xs font-medium text-[#94A3B8]"
        >
          Artwork
        </h3>
        {!hasSongDir && (
          <span className="text-xs text-[#94A3B8]">
            Requires song folder export
          </span>
        )}
      </div>
      <div className="rounded-xl border border-white/[0.08] bg-[#06080C]/85 divide-y divide-white/[0.06] overflow-hidden">
        {artSlots.map((slot) => {
          const activeUrl = slot.state.cleared
            ? ""
            : slot.state.stagedPath
              ? slot.state.previewUrl
                ? withTokenQuery(slot.state.previewUrl)
                : ""
              : slot.currentUrl
                ? withTokenQuery(slot.currentUrl)
                : "";
          const hasExistingOrStaged = Boolean(
            !slot.state.cleared && (slot.state.stagedPath || slot.currentUrl),
          );
          const pickAction = hasExistingOrStaged ? "Change" : "Choose";
          const statusText = slot.state.cleared
            ? "Will be removed on save"
            : slot.state.stagedPath
              ? basename(slot.state.stagedPath)
              : slot.currentUrl
                ? "Current image"
                : "None";

          return (
            <div
              key={slot.key}
              data-art-slot={slot.key}
              className="flex flex-col min-[460px]:flex-row min-[460px]:items-center gap-2 min-[460px]:gap-3 px-3 py-2.5 min-w-0"
            >
              <div className="flex items-center gap-2.5 min-[460px]:gap-3 min-w-0 flex-1">
                {activeUrl ? (
                  <img
                    src={activeUrl}
                    alt={`${slot.label} preview`}
                    className={`${slot.thumbClass} rounded-md object-cover border border-white/[0.12] shrink-0`}
                  />
                ) : (
                  <div
                    className={`${slot.thumbClass} rounded-md bg-[#131927] border border-white/[0.08] flex items-center justify-center text-[#94A3B8] shrink-0`}
                  >
                    <svg
                      width="15"
                      height="15"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="1.8"
                      aria-hidden="true"
                    >
                      <rect x="3" y="3" width="18" height="18" rx="2" />
                      <circle cx="8.5" cy="8.5" r="1.5" />
                      <polyline points="21 15 16 10 5 21" />
                    </svg>
                  </div>
                )}

                <div className="min-w-0 flex-1 overflow-hidden">
                  <div className="text-xs font-medium text-[#F8FAFC] truncate">
                    {slot.label}
                  </div>
                  <div className="text-xs text-[#94A3B8] truncate">
                    {statusText} · {slot.hint}
                  </div>
                </div>
              </div>

              <div className="flex items-center justify-end gap-1.5 shrink-0">
                <button
                  type="button"
                  disabled={busy || !hasSongDir}
                  aria-label={`${pickAction} ${slot.label}`}
                  onClick={() => onPickSlot(slot.key, slot.dialogTitle)}
                  className="h-7 px-2.5 rounded-lg border border-white/[0.12] bg-[#131927] hover:border-white/[0.24] hover:text-[#F8FAFC] text-xs text-[#E2E8F0] cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  {pickAction}
                </button>
                {slot.state.stagedPath || slot.state.cleared ? (
                  <Tooltip
                    side="top"
                    content={`Undo ${slot.label.toLowerCase()} change`}
                  >
                    <button
                      type="button"
                      disabled={busy}
                      aria-label={`Undo ${slot.label} change`}
                      onClick={() => onResetSlot(slot.key, EMPTY_ART)}
                      className="h-7 px-2 rounded-lg border border-white/[0.08] bg-[#131927] hover:border-white/[0.22] text-xs text-[#94A3B8] hover:text-white cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      Undo
                    </button>
                  </Tooltip>
                ) : slot.currentUrl && hasSongDir ? (
                  <Tooltip
                    side="top"
                    content={`Remove ${slot.label.toLowerCase()}`}
                  >
                    <button
                      type="button"
                      aria-label={`Remove ${slot.label}`}
                      disabled={busy}
                      onClick={() =>
                        onResetSlot(slot.key, {
                          stagedPath: null,
                          previewUrl: null,
                          cleared: true,
                        })
                      }
                      className="w-7 h-7 rounded-lg border border-white/[0.08] bg-[#131927] hover:border-[#FF3B5C]/55 hover:text-[#FF8FA3] text-[#94A3B8] inline-flex items-center justify-center cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
                ) : null}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
