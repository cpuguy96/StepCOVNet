import type { RefObject } from "react";
import type { ChartTrackOption } from "./chartConstants";

export interface DesktopPauseSongPickerProps {
  tracks: ReadonlyArray<ChartTrackOption>;
  selectedTrack: ChartTrackOption;
  selectedTrackIdx: number;
  songChanged: boolean;
  songMenuOpen: boolean;
  activeSongIdx: number;
  songListboxId: string;
  songMenuRef: RefObject<HTMLDivElement | null>;
  songTriggerRef: RefObject<HTMLButtonElement | null>;
  songOptionRefs: RefObject<Array<HTMLButtonElement | null>>;
  onSetActiveSongIdx: (idx: number) => void;
  onSetSongMenuOpen: (open: boolean | ((prev: boolean) => boolean)) => void;
  onSelectTrackId: (trackId: string) => void;
}

/**
 * Custom listbox song switcher inside DesktopFullPauseOverlay.
 * Preserves aria-activedescendant, keyboard open, and pointer/keyboard focus return.
 */
export function DesktopPauseSongPicker({
  tracks,
  selectedTrack,
  selectedTrackIdx,
  songChanged,
  songMenuOpen,
  activeSongIdx,
  songListboxId,
  songMenuRef,
  songTriggerRef,
  songOptionRefs,
  onSetActiveSongIdx,
  onSetSongMenuOpen,
  onSelectTrackId,
}: DesktopPauseSongPickerProps) {
  return (
    <div ref={songMenuRef} className="relative">
      <button
        ref={songTriggerRef}
        type="button"
        aria-label={`Song: ${selectedTrack.title}`}
        aria-haspopup="listbox"
        aria-expanded={songMenuOpen}
        aria-controls={songMenuOpen ? songListboxId : undefined}
        aria-activedescendant={
          songMenuOpen ? `${songListboxId}-opt-${activeSongIdx}` : undefined
        }
        onClick={(e) => {
          if (e.detail > 0) e.currentTarget.blur();
          onSetActiveSongIdx(selectedTrackIdx);
          onSetSongMenuOpen((v) => !v);
        }}
        onKeyDown={(e) => {
          if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) return;
          if (!songMenuOpen && (e.code === "ArrowDown" || e.code === "ArrowUp")) {
            e.preventDefault();
            e.stopPropagation();
            onSetActiveSongIdx(selectedTrackIdx);
            onSetSongMenuOpen(true);
          }
        }}
        className={`w-full min-h-[36px] px-3 py-1.5 rounded-lg bg-[#070A10] border text-left text-xs font-medium text-[#F8FAFC] flex items-center justify-between gap-2 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
          songChanged
            ? "border-[#F59E0B]/60 hover:border-[#F59E0B]/80"
            : songMenuOpen
              ? "border-white/[0.24] bg-[#0B101C]"
              : "border-white/[0.14] hover:border-white/[0.24]"
        }`}
      >
        <span className="min-w-0 flex-1 inline-flex items-center gap-2">
          <svg
            width="13"
            height="13"
            viewBox="0 0 24 24"
            fill="none"
            stroke="#94A3B8"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
            className="shrink-0"
          >
            <path d="M9 18V5l12-2v13" />
            <circle cx="6" cy="18" r="3" />
            <circle cx="18" cy="16" r="3" />
          </svg>
          <span className="min-w-0 flex-1 leading-snug line-clamp-2 [text-wrap:balance]">
            {selectedTrack.title}
          </span>
        </span>
        <span className="inline-flex items-center gap-1.5 shrink-0">
          {selectedTrack.bpm ? (
            <span className="sc-mono tabular-nums text-xs text-[#94A3B8]">
              {Math.round(selectedTrack.bpm)} BPM
            </span>
          ) : null}
          <svg
            width="12"
            height="12"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2.4"
            strokeLinecap="round"
            strokeLinejoin="round"
            aria-hidden="true"
            className={`text-[#94A3B8] transition-transform duration-150 ${
              songMenuOpen ? "rotate-180 text-[#F8FAFC]" : ""
            }`}
          >
            <polyline points="6 9 12 15 18 9" />
          </svg>
        </span>
      </button>

      {songMenuOpen && (
        <ul
          id={songListboxId}
          role="listbox"
          aria-label="Available songs"
          className="absolute left-0 right-0 bottom-full mb-1.5 z-50 max-h-52 overflow-y-auto rounded-xl bg-[#0B101C]/98 backdrop-blur-md border border-white/[0.16] shadow-[0_20px_44px_-12px_rgba(0,0,0,0.85)] p-1.5 space-y-0.5"
        >
          {tracks.map((t, idx) => {
            const isSelected = t.id === selectedTrack.id;
            const isHighlighted = idx === activeSongIdx;
            return (
              <li key={t.id} role="none">
                <button
                  ref={(el) => {
                    songOptionRefs.current[idx] = el;
                  }}
                  id={`${songListboxId}-opt-${idx}`}
                  type="button"
                  role="option"
                  aria-selected={isSelected}
                  onMouseEnter={() => onSetActiveSongIdx(idx)}
                  onClick={(e) => {
                    if (e.detail > 0) e.currentTarget.blur();
                    onSelectTrackId(t.id);
                    onSetSongMenuOpen(false);
                    if (e.detail > 0) {
                      songTriggerRef.current?.blur();
                    } else {
                      songTriggerRef.current?.focus({ preventScroll: true });
                    }
                  }}
                  className={`w-full px-2.5 py-2 rounded-lg text-left text-xs flex items-center justify-between gap-2 transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70 ${
                    isSelected
                      ? "bg-[#1E293B] border border-white/[0.16] text-[#F8FAFC] font-semibold"
                      : isHighlighted
                        ? "bg-white/[0.08] border border-transparent text-[#F8FAFC] font-medium"
                        : "border border-transparent text-[#CBD5E1] hover:bg-white/[0.06] hover:text-[#F8FAFC] font-medium"
                  }`}
                >
                  <span className="min-w-0 flex-1 inline-flex items-center gap-2">
                    <svg
                      width="12"
                      height="12"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="#38BDF8"
                      strokeWidth="2.5"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                      className={`shrink-0 ${
                        isSelected ? "opacity-100" : "opacity-0"
                      }`}
                    >
                      <polyline points="20 6 9 17 4 12" />
                    </svg>
                    <span className="min-w-0 flex-1 leading-snug line-clamp-2 [text-wrap:balance]">
                      {t.title}
                    </span>
                  </span>
                  {t.bpm ? (
                    <span className="sc-mono tabular-nums text-xs text-[#94A3B8] shrink-0">
                      {Math.round(t.bpm)} BPM
                    </span>
                  ) : null}
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
