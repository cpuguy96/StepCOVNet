import { useEffect, useId, useRef, useState } from "react";
import { type ChartTrackOption, stepTrackIndex } from "./chartConstants";

export interface TrackSwitcherMenuProps {
  tracks: ReadonlyArray<ChartTrackOption>;
  activeTrackId?: string;
  isPlaying: boolean;
  /** True while mid-song in Play Along so the open song list warns of 0:00 reset. */
  midRun?: boolean;
  onSelectTrack: (trackId: string) => void;
}

export function TrackSwitcherMenu({
  tracks,
  activeTrackId,
  isPlaying,
  midRun = false,
  onSelectTrack,
}: TrackSwitcherMenuProps) {
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const listId = useId();

  const activeIdx = Math.max(
    0,
    tracks.findIndex((t) => t.id === activeTrackId),
  );
  const activeTrack = tracks[activeIdx] ?? tracks[0];

  // Auto-dismiss as soon as playback starts so incoming notes are never obscured
  useEffect(() => {
    if (isPlaying) setOpen(false);
  }, [isPlaying]);

  useEffect(() => {
    if (!open) return;

    const onPointerDown = (e: PointerEvent) => {
      if (
        rootRef.current &&
        e.target instanceof Node &&
        !rootRef.current.contains(e.target)
      ) {
        setOpen(false);
      }
    };

    // Capture phase so Escape closes the song menu before Full Height exits
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === "Escape") {
        // Hidden menus across responsive breakpoints must never swallow Escape
        if (rootRef.current && rootRef.current.offsetParent === null) {
          setOpen(false);
          return;
        }
        e.preventDefault();
        e.stopPropagation();
        setOpen(false);
        triggerRef.current?.focus();
      }
    };

    const mq =
      typeof window.matchMedia === "function"
        ? window.matchMedia("(min-width: 640px)")
        : null;
    const onBreakpointChange = () => setOpen(false);

    document.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown, true);
    mq?.addEventListener("change", onBreakpointChange);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown, true);
      mq?.removeEventListener("change", onBreakpointChange);
    };
  }, [open]);

  if (!activeTrack) return null;

  return (
    <div
      ref={rootRef}
      className="relative flex items-center gap-1 min-w-0 flex-1 sm:max-w-[320px]"
    >
      <button
        type="button"
        onClick={(e) => {
          if (e.detail > 0) e.currentTarget.blur();
          setOpen(false);
          const prevIdx = stepTrackIndex(activeIdx, -1, tracks.length);
          if (prevIdx >= 0) onSelectTrack(tracks[prevIdx].id);
        }}
        aria-label="Previous song"
        title="Previous song"
        className="hidden lg:inline-flex w-7 h-8 rounded-lg text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] items-center justify-center shrink-0 transition cursor-pointer"
      >
        <svg
          width="13"
          height="13"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.4"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <polyline points="15 18 9 12 15 6" />
        </svg>
      </button>

      <button
        ref={triggerRef}
        type="button"
        onClick={(e) => {
          if (e.detail > 0) e.currentTarget.blur();
          setOpen((v) => !v);
        }}
        aria-label="Switch song"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={listId}
        title="Switch song"
        className={`flex items-center justify-between gap-1.5 min-w-0 flex-1 h-10 sm:h-8 [@media(max-height:460px)]:h-8 px-2.5 sm:px-2 rounded-lg text-sm font-semibold transition cursor-pointer ${
          open
            ? "bg-white/[0.08] text-[#F8FAFC]"
            : "bg-transparent hover:bg-white/[0.06] text-[#F8FAFC]"
        }`}
      >
        <span className="inline-flex items-center gap-2 min-w-0 flex-1">
          <svg
            width="14"
            height="14"
            viewBox="0 0 24 24"
            fill="none"
            stroke="#38BDF8"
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
          <span className="truncate leading-normal">{activeTrack.title}</span>
        </span>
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
          className={`shrink-0 text-[#94A3B8] transition-transform duration-150 ${
            open ? "rotate-180 text-[#F8FAFC]" : ""
          }`}
        >
          <polyline points="6 9 12 15 18 9" />
        </svg>
      </button>

      <button
        type="button"
        onClick={(e) => {
          if (e.detail > 0) e.currentTarget.blur();
          setOpen(false);
          const nextIdx = stepTrackIndex(activeIdx, 1, tracks.length);
          if (nextIdx >= 0) onSelectTrack(tracks[nextIdx].id);
        }}
        aria-label="Next song"
        title="Next song"
        className="hidden lg:inline-flex w-7 h-8 rounded-lg text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] items-center justify-center shrink-0 transition cursor-pointer"
      >
        <svg
          width="13"
          height="13"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2.4"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <polyline points="9 18 15 12 9 6" />
        </svg>
      </button>

      {open && (
        <ul
          id={listId}
          role="listbox"
          aria-label="Available songs"
          className="absolute left-0 top-full mt-2 z-40 w-64 max-w-[calc(100vw-1.5rem)] max-h-[60vh] overflow-y-auto rounded-xl bg-[#0B101C]/98 backdrop-blur-md border border-white/[0.14] shadow-[0_20px_44px_-12px_rgba(0,0,0,0.85)] p-1.5 space-y-0.5"
        >
          {tracks.map((track) => {
            const selected = track.id === activeTrack.id;
            return (
              <li key={track.id} role="none">
                <button
                  type="button"
                  role="option"
                  aria-selected={selected}
                  onClick={(e) => {
                    if (e.detail > 0) e.currentTarget.blur();
                    setOpen(false);
                    onSelectTrack(track.id);
                  }}
                  className={`w-full min-h-[40px] sm:min-h-0 px-2.5 py-2 rounded-lg text-left text-xs flex items-center justify-between gap-2 transition cursor-pointer ${
                    selected
                      ? "bg-[#1E293B] border border-white/[0.16] text-[#F8FAFC] font-semibold"
                      : "border border-transparent text-[#CBD5E1] hover:bg-white/[0.06] hover:text-[#F8FAFC] font-medium"
                  }`}
                >
                  <span className="truncate">{track.title}</span>
                  {track.bpm ? (
                    <span className="sc-mono text-xs text-[#94A3B8] shrink-0">
                      {Math.round(track.bpm)} BPM
                    </span>
                  ) : null}
                </button>
              </li>
            );
          })}
          {midRun && (
            <li
              role="presentation"
              className="mt-1 pt-1.5 pb-1 px-2.5 border-t border-white/[0.08] text-xs text-[#94A3B8]"
            >
              Restarts from 0:00
            </li>
          )}
        </ul>
      )}
    </div>
  );
}
