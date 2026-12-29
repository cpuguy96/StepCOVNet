import { useEffect, useId, useRef, useState } from "react";
import { type ChartTrackOption, stepTrackIndex } from "./chartConstants";

export interface TrackSwitcherMenuProps {
  tracks: ReadonlyArray<ChartTrackOption>;
  activeTrackId?: string;
  isPlaying: boolean;
  onSelectTrack: (trackId: string) => void;
}

export function TrackSwitcherMenu({
  tracks,
  activeTrackId,
  isPlaying,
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
      className="relative flex items-center gap-1 min-w-0 flex-1 sm:max-w-[290px]"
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
        className="hidden lg:inline-flex w-7 h-8 rounded-lg border border-white/[0.1] bg-[#0B0F18] text-[#CBD5E1] hover:text-[#F8FAFC] hover:border-[#38BDF8]/50 items-center justify-center shrink-0 transition cursor-pointer"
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
        className={`flex items-center justify-between gap-1.5 min-w-0 flex-1 h-10 sm:h-8 [@media(max-height:460px)]:h-8 px-2.5 rounded-lg border text-xs font-semibold transition cursor-pointer ${
          open
            ? "border-[#38BDF8]/60 bg-[#131C2E] text-[#F8FAFC]"
            : "border-white/[0.12] bg-[#0B0F18] text-[#F8FAFC] hover:border-[#38BDF8]/55"
        }`}
      >
        <span className="truncate leading-normal">{activeTrack.title}</span>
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
            open ? "rotate-180 text-[#7DD3FC]" : ""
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
        className="hidden lg:inline-flex w-7 h-8 rounded-lg border border-white/[0.1] bg-[#0B0F18] text-[#CBD5E1] hover:text-[#F8FAFC] hover:border-[#38BDF8]/50 items-center justify-center shrink-0 transition cursor-pointer"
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
          className="absolute left-0 top-full mt-2 z-40 w-60 sm:w-64 max-w-[calc(100vw-1.5rem)] max-h-[60vh] overflow-y-auto rounded-xl bg-[#0D121F]/98 backdrop-blur-md border border-white/[0.14] shadow-[0_20px_44px_-12px_rgba(0,0,0,0.85)] p-1.5 space-y-0.5"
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
                      ? "bg-[#38BDF8]/15 border border-[#38BDF8]/40 text-[#F8FAFC] font-semibold"
                      : "border border-transparent text-[#CBD5E1] hover:bg-white/[0.06] hover:text-[#F8FAFC] font-medium"
                  }`}
                >
                  <span className="truncate">{track.title}</span>
                  {track.bpm ? (
                    <span className="sc-mono text-[10px] text-[#94A3B8] shrink-0">
                      {Math.round(track.bpm)} BPM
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
