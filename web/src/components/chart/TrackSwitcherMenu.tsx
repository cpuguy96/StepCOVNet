import { useEffect, useId, useRef, useState } from "react";
import { type ChartTrackOption, stepTrackIndex } from "./chartConstants";

export interface TrackSwitcherMenuProps {
  tracks: ReadonlyArray<ChartTrackOption>;
  activeTrackId?: string;
  isPlaying: boolean;
  /** True while mid-song in Play Along so the open song list warns it starts from the beginning. */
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
  const pendingFocusRef = useRef<"first" | "last" | null>(null);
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
    if (!open || isPlaying) {
      pendingFocusRef.current = null;
      return;
    }

    const focusTarget = pendingFocusRef.current;
    pendingFocusRef.current = null;
    if (focusTarget !== null) {
      const options = Array.from(
        rootRef.current?.querySelectorAll<HTMLButtonElement>(
          '[role="option"]:not(:disabled)',
        ) ?? [],
      );
      const selectedOption = options.find(
        (opt) => opt.getAttribute("aria-selected") === "true",
      );
      const fallbackOption =
        focusTarget === "last" ? options[options.length - 1] : options[0];
      (selectedOption ?? fallbackOption)?.focus({ preventScroll: true });
    }

    const onPointerDown = (e: PointerEvent) => {
      if (
        rootRef.current &&
        e.target instanceof Node &&
        !rootRef.current.contains(e.target)
      ) {
        setOpen(false);
      }
    };

    // Capture phase so Escape closes the song menu before Full Height exits,
    // and ArrowDown/ArrowUp/Home/End rove cleanly across listbox options.
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey) {
        return;
      }
      const hidden =
        rootRef.current !== null && rootRef.current.getClientRects().length === 0;
      if (e.key === "Escape" || e.code === "Escape") {
        if (e.repeat) return;
        // Hidden menus across responsive breakpoints must never swallow Escape
        if (hidden) {
          setOpen(false);
          return;
        }
        e.preventDefault();
        e.stopPropagation();
        setOpen(false);
        triggerRef.current?.focus({ preventScroll: true });
        return;
      }
      if (
        !hidden &&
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
          rootRef.current &&
          !rootRef.current.contains(target)
        ) {
          return;
        }
        const options = Array.from(
          rootRef.current?.querySelectorAll<HTMLButtonElement>(
            '[role="option"]:not(:disabled)',
          ) ?? [],
        );
        if (options.length === 0) return;
        e.preventDefault();
        e.stopPropagation();
        const curIdx = options.indexOf(document.activeElement as HTMLButtonElement);
        let nextIdx = 0;
        if (e.key === "ArrowDown") {
          nextIdx = curIdx < 0 ? 0 : (curIdx + 1) % options.length;
        } else if (e.key === "ArrowUp") {
          nextIdx = curIdx <= 0 ? options.length - 1 : curIdx - 1;
        } else if (e.key === "End") {
          nextIdx = options.length - 1;
        }
        options[nextIdx]?.focus({ preventScroll: true });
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
  }, [open, isPlaying]);

  if (!activeTrack) return null;

  return (
    <div
      ref={rootRef}
      className="relative flex items-center gap-1 min-w-0 max-w-[min(100%,340px)]"
      onBlur={(e) => {
        if (
          open &&
          e.relatedTarget instanceof Node &&
          !e.currentTarget.contains(e.relatedTarget)
        ) {
          setOpen(false);
        }
      }}
    >
      {tracks.length > 1 && (
        <div className="hidden lg:inline-flex items-center shrink-0">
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
            className="w-7 h-8 rounded-lg text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] inline-flex items-center justify-center shrink-0 transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
            type="button"
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              setOpen(false);
              const nextIdx = stepTrackIndex(activeIdx, 1, tracks.length);
              if (nextIdx >= 0) onSelectTrack(tracks[nextIdx].id);
            }}
            aria-label="Next song"
            title="Next song"
            className="w-7 h-8 rounded-lg text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] inline-flex items-center justify-center shrink-0 transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
        </div>
      )}

      <button
        ref={triggerRef}
        type="button"
        onClick={(e) => {
          pendingFocusRef.current = null;
          if (e.detail > 0) e.currentTarget.blur();
          setOpen((v) => !v);
        }}
        onKeyDown={(e) => {
          if (
            open ||
            isPlaying ||
            e.defaultPrevented ||
            e.repeat ||
            e.metaKey ||
            e.ctrlKey ||
            e.altKey ||
            e.shiftKey
          ) {
            return;
          }
          if (e.key === "ArrowDown" || e.key === "ArrowUp") {
            e.preventDefault();
            e.stopPropagation();
            pendingFocusRef.current = e.key === "ArrowUp" ? "last" : "first";
            setOpen(true);
          }
        }}
        aria-label={`Switch song: ${activeTrack.title}`}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        title="Switch song"
        className={`inline-flex items-center gap-1 sm:gap-1.5 min-w-0 max-w-full h-11 sm:h-8 [@media(max-height:460px)]:h-8 px-2 sm:px-2.5 rounded-lg border text-[13px] sm:text-sm font-semibold transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
          open
            ? "bg-[#1E293B] border-white/[0.22] text-[#F8FAFC]"
            : "bg-white/[0.04] border-white/[0.12] hover:bg-white/[0.08] hover:border-white/[0.22] text-[#F8FAFC]"
        }`}
      >
        <svg
          width="14"
          height="14"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
          className="hidden min-[400px]:block shrink-0 text-[#94A3B8]"
        >
          <path d="M9 18V5l12-2v13" />
          <circle cx="6" cy="18" r="3" />
          <circle cx="18" cy="16" r="3" />
        </svg>
        <span className="truncate leading-normal min-w-0">
          {activeTrack.title}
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
                    const isPointer = e.detail > 0;
                    if (isPointer) e.currentTarget.blur();
                    setOpen(false);
                    onSelectTrack(track.id);
                    if (!isPointer) triggerRef.current?.focus({ preventScroll: true });
                  }}
                  className={`w-full min-h-[44px] sm:min-h-0 px-2.5 py-2 rounded-lg text-left text-xs flex items-center justify-between gap-2 transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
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
              className="mt-1 pt-1.5 pb-1 px-2.5 border-t border-white/[0.08] text-xs text-[#94A3B8] flex items-center gap-1.5"
            >
              <svg
                width="11"
                height="11"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
                className="shrink-0"
              >
                <polyline points="1 4 1 10 7 10" />
                <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
              </svg>
              <span>Starts from the beginning</span>
            </li>
          )}
        </ul>
      )}
    </div>
  );
}
