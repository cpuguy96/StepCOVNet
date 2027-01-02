import { useEffect, useId, useRef, useState } from "react";
import type { ScrollDirection } from "./ChartCanvasRenderer";
import { DesktopPauseSongPicker } from "./DesktopPauseSongPicker";
import { DifficultyStrip } from "./DifficultyStrip";
import { useModalFocusRestore } from "./useModalFocusRestore";
import {
  DIFF_DOT_COLORS,
  DIFF_TONAL_TEXT,
  formatSpeed,
  MAX_SPEED,
  MIN_SPEED,
  SPEED_STEP,
  type ChartTrackOption,
  type DifficultyChoice,
} from "./chartConstants";
import type { DifficultyName } from "./SmParser";

export interface DesktopFullPauseOverlayProps {
  title: string;
  charts: ReadonlyArray<DifficultyChoice>;
  activeDifficulty: DifficultyName;
  meter?: number;
  tracks?: ReadonlyArray<ChartTrackOption>;
  activeTrackId?: string;
  speed: number;
  scrollDirection: ScrollDirection;
  isMuted: boolean;
  volume: number;
  volumeAdjustable: boolean;
  onResume: () => void;
  onRestart: () => void;
  onExitFullHeight: () => void;
  onStepSpeed: (delta: number) => void;
  onSetDirection: (dir: ScrollDirection) => void;
  onToggleMute: () => void;
  onVolumeChange: (nextVol: number) => void;
  onApplyRestart: (next: {
    difficulty: DifficultyName;
    trackId?: string;
  }) => void;
}

export type DesktopFullPauseEscapeAction =
  | "close-song-menu"
  | "revert-staged"
  | "exit-full-height";

/**
 * Resolve Escape inside Full-Screen Desktop Pause:
 * 1. Close an open Song listbox first.
 * 2. Revert dirty staged difficulty/song edits before exiting.
 * 3. Otherwise exit full height cleanly into Inline Pause (Space resumes).
 */
export function resolveDesktopFullPauseEscapeAction(state: {
  songMenuOpen: boolean;
  willRestart: boolean;
}): DesktopFullPauseEscapeAction {
  if (state.songMenuOpen) return "close-song-menu";
  if (state.willRestart) return "revert-staged";
  return "exit-full-height";
}

/**
 * Full-Screen Desktop 2-column landscape Pause & settings overlay (580-616px).
 * Covers the Zen HUD behind full-viewport --sc-scrim; Space resumes cleanly,
 * Enter applies dirty staged edits, and Esc closes the Song menu, reverts dirty
 * staged edits, or exits full height into Inline Pause.
 */
export function DesktopFullPauseOverlay({
  title,
  charts,
  activeDifficulty,
  meter,
  tracks,
  activeTrackId,
  speed,
  scrollDirection,
  isMuted,
  volume,
  volumeAdjustable,
  onResume,
  onRestart,
  onExitFullHeight,
  onStepSpeed,
  onSetDirection,
  onToggleMute,
  onVolumeChange,
  onApplyRestart,
}: DesktopFullPauseOverlayProps) {
  const [stagedDiff, setStagedDiff] = useState<DifficultyName>(activeDifficulty);
  const [stagedTrackId, setStagedTrackId] = useState<string | undefined>(
    activeTrackId,
  );
  const [songMenuOpen, setSongMenuOpen] = useState(false);
  const [activeSongIdx, setActiveSongIdx] = useState(0);
  const backdropRef = useRef<HTMLDivElement>(null);
  const dialogRef = useRef<HTMLDivElement>(null);
  const songMenuRef = useRef<HTMLDivElement>(null);
  const songTriggerRef = useRef<HTMLButtonElement>(null);
  const songOptionRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const titleId = useId();
  const songListboxId = useId();

  useEffect(() => {
    setStagedDiff(activeDifficulty);
    setStagedTrackId(activeTrackId);
    setSongMenuOpen(false);
  }, [activeDifficulty, activeTrackId]);

  useModalFocusRestore(dialogRef, backdropRef);

  useEffect(() => {
    if (!songMenuOpen) return;
    songOptionRefs.current[activeSongIdx]?.scrollIntoView?.({
      block: "nearest",
    });
  }, [songMenuOpen, activeSongIdx]);

  const hasTracks = Boolean(tracks && tracks.length > 1);
  useEffect(() => {
    if (!hasTracks && songMenuOpen) setSongMenuOpen(false);
  }, [hasTracks, songMenuOpen]);
  const selectedTrackIdx =
    hasTracks && tracks
      ? Math.max(
          0,
          tracks.findIndex(
            (t) => t.id === (stagedTrackId ?? activeTrackId ?? tracks[0]?.id),
          ),
        )
      : 0;
  const selectedTrack = hasTracks && tracks ? tracks[selectedTrackIdx] : undefined;
  const diffChanged = stagedDiff !== activeDifficulty;
  const songChanged =
    Boolean(hasTracks && stagedTrackId && stagedTrackId !== activeTrackId);
  const willRestart = diffChanged || songChanged;
  const displayedVol = isMuted ? 0 : Math.round(volume * 100);

  useEffect(() => {
    if (!songMenuOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      if (
        songMenuRef.current &&
        e.target instanceof Node &&
        !songMenuRef.current.contains(e.target)
      ) {
        setSongMenuOpen(false);
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    return () => document.removeEventListener("pointerdown", onPointerDown);
  }, [songMenuOpen]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.altKey || e.repeat) {
        return;
      }
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      const isRangeInput =
        tag === "INPUT" && (target as HTMLInputElement).type === "range";
      const isFormField =
        (!isRangeInput && tag === "INPUT") ||
        tag === "SELECT" ||
        tag === "TEXTAREA";
      const menuActive = Boolean(songMenuOpen && hasTracks && tracks);

      if (e.key === "Escape" || e.code === "Escape") {
        if (!menuActive && isFormField) return;
        const otherOverlay = Array.from(
          document.querySelectorAll<HTMLElement>(
            '[role="tooltip"], [aria-modal="true"], [role="dialog"], [role="alertdialog"], [role="menu"]',
          ),
        ).some(
          (el) =>
            el !== backdropRef.current &&
            !backdropRef.current?.contains(el) &&
            !el.contains(backdropRef.current) &&
            el.getClientRects().length > 0,
        );
        if (otherOverlay) return;
        e.preventDefault();
        e.stopPropagation();
        const action = resolveDesktopFullPauseEscapeAction({
          songMenuOpen: menuActive,
          willRestart,
        });
        if (action === "close-song-menu") {
          setSongMenuOpen(false);
          songTriggerRef.current?.focus({ preventScroll: true });
        } else if (action === "revert-staged") {
          setStagedDiff(activeDifficulty);
          setStagedTrackId(activeTrackId);
          dialogRef.current?.focus({ preventScroll: true });
        } else {
          onExitFullHeight();
        }
        return;
      }

      if (menuActive && tracks) {
        if (e.code === "ArrowDown") {
          e.preventDefault();
          e.stopPropagation();
          setActiveSongIdx((idx) => Math.min(tracks.length - 1, idx + 1));
          return;
        }
        if (e.code === "ArrowUp") {
          e.preventDefault();
          e.stopPropagation();
          setActiveSongIdx((idx) => Math.max(0, idx - 1));
          return;
        }
        if (e.code === "Home") {
          e.preventDefault();
          e.stopPropagation();
          setActiveSongIdx(0);
          return;
        }
        if (e.code === "End") {
          e.preventDefault();
          e.stopPropagation();
          setActiveSongIdx(tracks.length - 1);
          return;
        }
        if (e.code === "Enter" || e.code === "Space") {
          e.preventDefault();
          e.stopPropagation();
          const chosen = tracks[activeSongIdx];
          if (chosen) setStagedTrackId(chosen.id);
          setSongMenuOpen(false);
          songTriggerRef.current?.focus({ preventScroll: true });
          return;
        }
        if (e.code === "Tab") {
          setSongMenuOpen(false);
        }
      }
      if (isFormField) return;
      if (e.code === "Tab" && dialogRef.current) {
        const focusables = Array.from(
          dialogRef.current.querySelectorAll<HTMLElement>(
            'button:not([disabled]):not([aria-hidden="true"]), input:not([disabled]):not([aria-hidden="true"]), [tabindex]:not([tabindex="-1"]):not([aria-hidden="true"])',
          ),
        ).filter((el) => el.offsetParent !== null);
        if (focusables.length > 0) {
          const first = focusables[0];
          const last = focusables[focusables.length - 1];
          const active = document.activeElement as HTMLElement | null;
          if (e.shiftKey) {
            if (
              !active ||
              active === first ||
              active === dialogRef.current ||
              !dialogRef.current.contains(active)
            ) {
              e.preventDefault();
              last.focus({ preventScroll: true });
            }
          } else if (!active || active === last || !dialogRef.current.contains(active)) {
            e.preventDefault();
            first.focus({ preventScroll: true });
          }
        }
        return;
      }
      if (e.code === "Space" && !willRestart) {
        const onInteractive = Boolean(
          target?.closest?.("button, a, [role='button']"),
        );
        if (onInteractive) return;
        e.preventDefault();
        e.stopPropagation();
        onResume();
        return;
      }
      if (e.code === "Enter" && willRestart) {
        const onInteractive = Boolean(
          target?.closest?.("button, a, [role='button']"),
        );
        if (onInteractive) return;
        e.preventDefault();
        e.stopPropagation();
        onApplyRestart({ difficulty: stagedDiff, trackId: stagedTrackId });
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [
    activeDifficulty,
    activeSongIdx,
    activeTrackId,
    hasTracks,
    onApplyRestart,
    onExitFullHeight,
    onResume,
    songMenuOpen,
    stagedDiff,
    stagedTrackId,
    tracks,
    willRestart,
  ]);

  return (
    <div
      ref={backdropRef}
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      className="absolute inset-0 z-30 flex items-center justify-center p-6 bg-[#06080C]/75 backdrop-blur-[2px]"
    >
      <div
        ref={dialogRef}
        tabIndex={-1}
        className="w-full max-w-[616px] rounded-2xl bg-[#0B101C]/96 border border-white/[0.14] shadow-2xl grid grid-cols-1 sm:grid-cols-[228px_1fr] focus:outline-none"
      >
        {/* Left column: Context + Actions */}
        <div className="p-5 flex flex-col justify-between gap-4 border-b sm:border-b-0 sm:border-r border-white/[0.08] bg-[#06080C]/35 rounded-t-2xl sm:rounded-t-none sm:rounded-l-2xl">
          <div className="space-y-1.5">
            <h2 id={titleId} className="text-base font-bold text-[#F8FAFC]">
              Paused
            </h2>
            <div className="text-sm font-medium text-[#CBD5E1] leading-snug [text-wrap:balance] line-clamp-2">
              {title}
            </div>
            <div className="pt-0.5 inline-flex items-center gap-1.5 text-xs">
              <span
                className={`w-1.5 h-1.5 rounded-full shrink-0 ${DIFF_DOT_COLORS[activeDifficulty]}`}
                aria-hidden="true"
              />
              <span className={`font-semibold ${DIFF_TONAL_TEXT[activeDifficulty]}`}>
                {activeDifficulty}
              </span>
              {meter !== undefined && (
                <span className="px-1.5 py-0.5 rounded bg-white/[0.08] sc-mono tabular-nums text-[#F8FAFC] leading-none">
                  Lv {meter}
                </span>
              )}
            </div>
          </div>

          <div className="space-y-2">
            <button
              type="button"
              onClick={(e) => {
                if (e.detail > 0) e.currentTarget.blur();
                if (willRestart) {
                  onApplyRestart({
                    difficulty: stagedDiff,
                    trackId: stagedTrackId,
                  });
                } else {
                  onResume();
                }
              }}
              className="btn-accent w-full h-10 px-3 rounded-lg text-xs font-semibold text-white inline-flex items-center justify-center gap-2 whitespace-nowrap cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#0B101C]"
            >
              <span>{willRestart ? "Apply & restart" : "Resume"}</span>
              <kbd className="px-1.5 py-0.5 rounded bg-black/28 text-xs sc-mono text-[#F8FAFC] leading-none shrink-0">
                {willRestart ? "Enter" : "Space"}
              </kbd>
            </button>

            <button
              type="button"
              onClick={(e) => {
                if (e.detail > 0) e.currentTarget.blur();
                onRestart();
              }}
              title="Restart song (Shift+R)"
              aria-keyshortcuts="Shift+R"
              className="w-full h-9 px-3 rounded-lg bg-[#131927] border border-white/[0.14] hover:border-white/[0.24] text-xs font-medium text-[#E2E8F0] inline-flex items-center justify-center gap-1.5 whitespace-nowrap cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
                <polyline points="1 4 1 10 7 10" />
                <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
              </svg>
              <span>Restart</span>
            </button>

            <button
              type="button"
              onClick={(e) => {
                if (e.detail > 0) e.currentTarget.blur();
                onExitFullHeight();
              }}
              title={willRestart ? "Exit full height" : "Exit full height (Esc)"}
              aria-keyshortcuts={willRestart ? undefined : "Escape"}
              className="w-full h-9 px-3 rounded-lg text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] inline-flex items-center justify-center gap-1.5 whitespace-nowrap cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              <svg
                width="13"
                height="13"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.1"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
                className="shrink-0"
              >
                <polyline points="4 14 10 14 10 20" />
                <polyline points="20 10 14 10 14 4" />
                <line x1="14" y1="10" x2="21" y2="3" />
                <line x1="3" y1="21" x2="10" y2="14" />
              </svg>
              <span>Exit full height</span>
              {!willRestart && (
                <kbd className="px-1.5 py-0.5 rounded bg-white/[0.08] text-xs sc-mono text-[#94A3B8] leading-none shrink-0">
                  Esc
                </kbd>
              )}
            </button>
          </div>
        </div>

        {/* Right column: Direct mouse+keyboard desktop controls (zero orphan sub-headers) */}
        <div className="p-5 space-y-4">
          <div className="space-y-3">
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="space-y-1">
                <span className="font-medium text-[#E2E8F0]">Scroll Speed</span>
                <div className="h-8 flex items-center rounded-lg overflow-hidden bg-[#070A10] border border-white/[0.14] sc-mono tabular-nums">
                  <button
                    type="button"
                    disabled={speed <= MIN_SPEED}
                    onClick={(e) => {
                      if (e.detail > 0) e.currentTarget.blur();
                      onStepSpeed(-SPEED_STEP);
                    }}
                    aria-label="Decrease scroll speed"
                    className="w-8 h-full rounded-l-lg flex items-center justify-center border-r border-white/[0.08] text-[#CBD5E1] hover:text-white cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                  >
                    −
                  </button>
                  <span
                    role="status"
                    aria-live="polite"
                    aria-atomic="true"
                    className="flex-1 text-center font-semibold text-[#F8FAFC]"
                  >
                    {formatSpeed(speed)}
                  </span>
                  <button
                    type="button"
                    disabled={speed >= MAX_SPEED}
                    onClick={(e) => {
                      if (e.detail > 0) e.currentTarget.blur();
                      onStepSpeed(SPEED_STEP);
                    }}
                    aria-label="Increase scroll speed"
                    className="w-8 h-full rounded-r-lg flex items-center justify-center border-l border-white/[0.08] text-[#CBD5E1] hover:text-white cursor-pointer disabled:opacity-30 disabled:cursor-not-allowed focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#38BDF8]/70"
                  >
                    +
                  </button>
                </div>
              </div>

              <div className="space-y-1">
                <span className="font-medium text-[#E2E8F0]">Direction</span>
                <div
                  role="group"
                  aria-label="Direction"
                  className="h-8 grid grid-cols-2 p-0.5 rounded-lg bg-[#070A10] border border-white/[0.14]"
                >
                  <button
                    type="button"
                    aria-pressed={scrollDirection === "up"}
                    onClick={(e) => {
                      if (e.detail > 0) e.currentTarget.blur();
                      onSetDirection("up");
                    }}
                    className={`rounded-md text-xs cursor-pointer inline-flex items-center justify-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10 ${
                      scrollDirection === "up"
                        ? "bg-[#1E293B] text-[#F8FAFC] font-semibold"
                        : "text-[#94A3B8] font-medium"
                    }`}
                  >
                    <span aria-hidden="true">↑</span>
                    <span>Up</span>
                  </button>
                  <button
                    type="button"
                    aria-pressed={scrollDirection === "down"}
                    onClick={(e) => {
                      if (e.detail > 0) e.currentTarget.blur();
                      onSetDirection("down");
                    }}
                    className={`rounded-md text-xs cursor-pointer inline-flex items-center justify-center gap-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:z-10 ${
                      scrollDirection === "down"
                        ? "bg-[#1E293B] text-[#F8FAFC] font-semibold"
                        : "text-[#94A3B8] font-medium"
                    }`}
                  >
                    <span aria-hidden="true">↓</span>
                    <span>Down</span>
                  </button>
                </div>
              </div>
            </div>

            {volumeAdjustable && (
              <div className="space-y-1 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-medium text-[#E2E8F0]">Volume</span>
                  <span className="sc-mono tabular-nums font-semibold text-[#F8FAFC]">
                    {displayedVol}%
                  </span>
                </div>
                <div className="h-8 px-2.5 rounded-lg bg-[#070A10] border border-white/[0.14] flex items-center gap-2.5">
                  <button
                    type="button"
                    onClick={(e) => {
                      if (e.detail > 0) e.currentTarget.blur();
                      onToggleMute();
                    }}
                    aria-pressed={isMuted}
                    aria-label="Mute audio"
                    aria-keyshortcuts="Shift+M"
                    title={
                      isMuted ? "Unmute audio (Shift+M)" : "Mute audio (Shift+M)"
                    }
                    className="rounded p-0.5 -m-0.5 text-[#CBD5E1] hover:text-white cursor-pointer shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                  >
                    {displayedVol === 0 ? (
                      <svg
                        width="15"
                        height="15"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        aria-hidden="true"
                      >
                        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                        <line x1="23" y1="9" x2="17" y2="15" />
                        <line x1="17" y1="9" x2="23" y2="15" />
                      </svg>
                    ) : (
                      <svg
                        width="15"
                        height="15"
                        viewBox="0 0 24 24"
                        fill="none"
                        stroke="currentColor"
                        strokeWidth="2"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        aria-hidden="true"
                      >
                        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5" />
                        <path d="M15.54 8.46a5 5 0 0 1 0 7.07" />
                      </svg>
                    )}
                  </button>
                  <input
                    type="range"
                    min={0}
                    max={100}
                    step={2}
                    value={displayedVol}
                    onChange={(e) =>
                      onVolumeChange(Number.parseFloat(e.target.value) / 100)
                    }
                    onPointerUp={(e) => e.currentTarget.blur()}
                    aria-label="Audio volume"
                    aria-valuetext={`${displayedVol}%`}
                    style={{
                      background: `linear-gradient(to right, #CBD5E1 0%, #CBD5E1 ${displayedVol}%, rgba(255,255,255,0.14) ${displayedVol}%, rgba(255,255,255,0.14) 100%)`,
                    }}
                    className="sc-volume-range flex-1 w-full min-w-0 h-1 rounded-full cursor-pointer"
                  />
                </div>
              </div>
            )}
          </div>

          {/* Gestalt Common Region inset group binding Difficulty + Song unmistakably (0px shift) */}
          {(charts.length > 1 || hasTracks) && (
            <div className="space-y-2 pt-3.5 border-t border-white/[0.08]">
              <div
                className={`rounded-xl p-2.5 space-y-2.5 bg-[#06080C]/75 border transition-colors ${
                  willRestart ? "border-[#F59E0B]/50" : "border-white/[0.08]"
                }`}
              >
                {charts.length > 1 && (
                  <DifficultyStrip
                    charts={charts}
                    selected={stagedDiff}
                    onSelect={setStagedDiff}
                  />
                )}

                {hasTracks && tracks && selectedTrack && (
                  <DesktopPauseSongPicker
                    tracks={tracks}
                    selectedTrack={selectedTrack}
                    selectedTrackIdx={selectedTrackIdx}
                    songChanged={songChanged}
                    songMenuOpen={songMenuOpen}
                    activeSongIdx={activeSongIdx}
                    songListboxId={songListboxId}
                    songMenuRef={songMenuRef}
                    songTriggerRef={songTriggerRef}
                    songOptionRefs={songOptionRefs}
                    onSetActiveSongIdx={setActiveSongIdx}
                    onSetSongMenuOpen={setSongMenuOpen}
                    onSelectTrackId={setStagedTrackId}
                  />
                )}
              </div>

              <div className="flex items-center justify-between gap-2 text-xs min-h-[20px] px-0.5">
                <span
                  className={`inline-flex items-center gap-1.5 ${
                    willRestart ? "text-[#FBBF24]" : "text-[#94A3B8]"
                  }`}
                >
                  <svg
                    width="12"
                    height="12"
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
                  <span role="status" aria-live="polite" aria-atomic="true">
                    {willRestart
                      ? songChanged
                        ? "Starts new song from the start"
                        : `Starts over on ${stagedDiff}`
                      : hasTracks
                        ? "Switching difficulty or song starts over"
                        : "Starts the song over"}
                  </span>
                </span>
                <button
                  type="button"
                  disabled={!willRestart}
                  aria-hidden={!willRestart}
                  tabIndex={willRestart ? 0 : -1}
                  title={willRestart ? "Undo staged changes (Esc)" : undefined}
                  aria-keyshortcuts={willRestart ? "Escape" : undefined}
                  onClick={(e) => {
                    if (e.detail > 0) e.currentTarget.blur();
                    setStagedDiff(activeDifficulty);
                    setStagedTrackId(activeTrackId);
                    setSongMenuOpen(false);
                  }}
                  className={`rounded px-1 -mx-1 text-xs font-medium text-[#7DD3FC] hover:text-[#BAE6FD] cursor-pointer shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 ${
                    willRestart ? "" : "invisible pointer-events-none"
                  }`}
                >
                  Undo
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
