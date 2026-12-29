import type { ChangeEvent, RefObject } from "react";
import type { ScrollDirection } from "./ChartCanvasRenderer";
import { ControlsHelpButton } from "./ControlsHelpButton";
import { DifficultySwitcherMenu } from "./DifficultySwitcherMenu";
import { TrackSwitcherMenu } from "./TrackSwitcherMenu";
import {
  type ChartTrackOption,
  DEFAULT_VOLUME,
  formatSpeed,
  MAX_SPEED,
  MIN_SPEED,
  SPEED_STEP,
} from "./chartConstants";
import type { DifficultyName, ParsedChart } from "./SmParser";

export interface MobilePlayTopBarProps {
  title: string;
  tracks?: ReadonlyArray<ChartTrackOption>;
  activeTrackId?: string;
  onSelectTrack?: (trackId: string) => void;
  charts: ReadonlyArray<ParsedChart>;
  activeDifficulty: DifficultyName | undefined;
  speed: number;
  scrollDirection?: ScrollDirection;
  isPlaying: boolean;
  isMuted: boolean;
  volume?: number;
  volumeAdjustable?: boolean;
  currentTime: number;
  totalSec: number;
  progressFillRef?: RefObject<HTMLDivElement | null>;
  exitLabel?: string;
  onExit: () => void;
  onSelectDifficulty: (difficulty: DifficultyName) => void;
  onStepSpeed: (delta: number) => void;
  onToggleScrollDirection?: () => void;
  onToggleMute: () => void;
  onVolumeChange?: (e: ChangeEvent<HTMLInputElement>) => void;
  onRestart: () => void;
  onTogglePlayback: () => void;
}

/**
 * Top safe-zone control bar for the full-viewport Play Along stage (mobile & desktop full height).
 * Keeps Exit, Song Switcher, Difficulty, Speed, Mute, Restart, Pause, and progress strictly
 * ABOVE the playfield so rapid bottom taps can never mis-tap controls.
 *
 * Mobile (<640px) uses a spacious two-row layout so the song title never truncates to a tiny sliver
 * and every touch button has generous breathing room.
 */
export function MobilePlayTopBar({
  title,
  tracks,
  activeTrackId,
  onSelectTrack,
  charts,
  activeDifficulty,
  speed,
  scrollDirection = "up",
  isPlaying,
  isMuted,
  volume = DEFAULT_VOLUME,
  volumeAdjustable = false,
  currentTime,
  totalSec,
  progressFillRef,
  exitLabel = "Exit Play Along",
  onExit,
  onSelectDifficulty,
  onStepSpeed,
  onToggleScrollDirection,
  onToggleMute,
  onVolumeChange,
  onRestart,
  onTogglePlayback,
}: MobilePlayTopBarProps) {
  const isDownscroll = scrollDirection === "down";
  const scrollDirAriaLabel = isDownscroll
    ? "Scroll direction: Downscroll. Switch to Upscroll"
    : "Scroll direction: Upscroll. Switch to Downscroll";
  const canSwitchTrack = Boolean(tracks && tracks.length > 1 && onSelectTrack);
  const maxSec = Math.max(1, Math.round(totalSec));
  const clampedNow = Math.min(maxSec, Math.max(0, Math.round(currentTime)));
  const displayedVolume = isMuted ? 0 : volume;
  const volumePct = Math.round(displayedVolume * 100);
  const showVolumeSlider = Boolean(volumeAdjustable && onVolumeChange);

  const muteIcon =
    displayedVolume === 0 ? (
      <svg
        width="16"
        height="16"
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
    ) : displayedVolume < 0.5 ? (
      <svg
        width="16"
        height="16"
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
    ) : (
      <svg
        width="16"
        height="16"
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
        <path d="M19.07 4.93a10 10 0 0 1 0 14.14" />
      </svg>
    );

  const restartIcon = (
    <svg
      width="14"
      height="14"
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
  );

  const playPauseIcon = isPlaying ? (
    <svg
      width="12"
      height="12"
      viewBox="0 0 24 24"
      fill="currentColor"
      aria-hidden="true"
    >
      <rect x="6" y="4" width="4" height="16" rx="1" />
      <rect x="14" y="4" width="4" height="16" rx="1" />
    </svg>
  ) : (
    <svg
      width="12"
      height="12"
      viewBox="0 0 24 24"
      fill="currentColor"
      aria-hidden="true"
      className="translate-x-[1px]"
    >
      <polygon points="6 4 20 12 6 20 6 4" />
    </svg>
  );

  const playAriaLabel = isPlaying
    ? "Pause song"
    : currentTime > 0.25
      ? "Resume song"
      : "Start Play Along";

  return (
    <div
      className="relative z-30 shrink-0 bg-[#090D16]/95 border-b border-white/[0.09] pt-[max(0.5rem,env(safe-area-inset-top))] [@media(max-height:460px)]:pt-[max(0.25rem,env(safe-area-inset-top))]"
      style={{ touchAction: "manipulation" }}
    >
      {/* MOBILE LAYOUT (< 640px): 2 airy rows — Row 1 (Exit · Full Song Switcher · Restart · Play), Row 2 (Difficulty · Speed · Mute) */}
      <div className="sm:hidden pl-[max(0.75rem,env(safe-area-inset-left))] pr-[max(0.75rem,env(safe-area-inset-right))] pb-2 [@media(max-height:460px)]:pb-1 space-y-1.5 [@media(max-height:460px)]:space-y-1">
        {/* Mobile Row 1: 40x40px touch targets */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onExit();
            }}
            aria-label={exitLabel}
            className="w-10 h-10 [@media(max-height:460px)]:w-8 [@media(max-height:460px)]:h-8 rounded-lg border border-white/[0.12] bg-white/[0.04] text-[#E2E8F0] active:bg-white/[0.1] inline-flex items-center justify-center shrink-0 cursor-pointer"
          >
            <svg
              width="16"
              height="16"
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

          {canSwitchTrack && tracks && onSelectTrack ? (
            <TrackSwitcherMenu
              tracks={tracks}
              activeTrackId={activeTrackId}
              isPlaying={isPlaying}
              onSelectTrack={onSelectTrack}
            />
          ) : (
            <span className="flex-1 min-w-0 text-xs font-semibold text-[#F8FAFC] truncate">
              {title}
            </span>
          )}

          <div className="flex items-center gap-1.5 shrink-0">
            {currentTime > 0.25 && (
              <button
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  onRestart();
                }}
                aria-label="Restart song"
                aria-keyshortcuts="Shift+R"
                title="Restart song (Shift+R)"
                className="w-10 h-10 [@media(max-height:460px)]:w-8 [@media(max-height:460px)]:h-8 rounded-lg border border-white/[0.1] bg-[#0B0F18] text-[#CBD5E1] active:bg-[#161D2E] inline-flex items-center justify-center shrink-0 cursor-pointer"
              >
                {restartIcon}
              </button>
            )}
            <button
              type="button"
              onClick={(e) => {
                e.currentTarget.blur();
                onTogglePlayback();
              }}
              aria-label={playAriaLabel}
              className="btn-accent w-10 h-10 [@media(max-height:460px)]:w-8 [@media(max-height:460px)]:h-8 rounded-lg inline-flex items-center justify-center shrink-0 cursor-pointer"
            >
              {playPauseIcon}
            </button>
          </div>
        </div>

        {/* Mobile Row 2: Full Difficulty Pill · Spacious Speed Stepper · Scroll Dir · Mute */}
        <div className="flex flex-wrap items-center justify-between gap-1.5 min-[380px]:gap-2">
          <DifficultySwitcherMenu
            charts={charts}
            activeDifficulty={activeDifficulty}
            isPlaying={isPlaying}
            onSelectDifficulty={onSelectDifficulty}
          />

          <div className="flex items-center gap-1.5 shrink-0 ml-auto">
            <div
              className="inline-flex items-center h-10 [@media(max-height:460px)]:h-8 rounded-lg bg-[#0B0F18] border border-white/[0.1] text-xs sc-mono overflow-hidden"
              role="group"
              aria-label="Scroll speed"
            >
              <button
                type="button"
                disabled={speed <= MIN_SPEED}
                onClick={(e) => {
                  if (e.detail > 0) e.currentTarget.blur();
                  onStepSpeed(-SPEED_STEP);
                }}
                aria-label="Decrease scroll speed"
                className="w-8 min-[390px]:w-9 h-full inline-flex items-center justify-center text-[#CBD5E1] active:bg-[#161D2E] disabled:opacity-35 cursor-pointer"
              >
                <svg
                  width="11"
                  height="11"
                  viewBox="0 0 12 12"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  aria-hidden="true"
                >
                  <line x1="2.5" y1="6" x2="9.5" y2="6" />
                </svg>
              </button>
              <span
                aria-live="polite"
                className="w-10 text-center inline-flex items-center justify-center h-full leading-none text-[#60A5FA] font-semibold select-none"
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
                className="w-8 min-[390px]:w-9 h-full inline-flex items-center justify-center text-[#CBD5E1] active:bg-[#161D2E] disabled:opacity-35 cursor-pointer"
              >
                <svg
                  width="11"
                  height="11"
                  viewBox="0 0 12 12"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  aria-hidden="true"
                >
                  <line x1="2.5" y1="6" x2="9.5" y2="6" />
                  <line x1="6" y1="2.5" x2="6" y2="9.5" />
                </svg>
              </button>
            </div>

            {onToggleScrollDirection && (
              <button
                type="button"
                aria-pressed={isDownscroll}
                aria-label={scrollDirAriaLabel}
                title={
                  isDownscroll ? "Switch to Upscroll" : "Switch to Downscroll"
                }
                onClick={(e) => {
                  e.currentTarget.blur();
                  onToggleScrollDirection();
                }}
                className={
                  isDownscroll
                    ? "w-10 h-10 min-w-[40px] min-h-[40px] [@media(max-height:460px)]:w-8 [@media(max-height:460px)]:h-8 [@media(max-height:460px)]:min-w-[32px] [@media(max-height:460px)]:min-h-[32px] rounded-lg border border-[#38BDF8]/55 bg-[#38BDF8]/12 text-[#7DD3FC] text-xs font-semibold inline-flex items-center justify-center shrink-0 cursor-pointer"
                    : "w-10 h-10 min-w-[40px] min-h-[40px] [@media(max-height:460px)]:w-8 [@media(max-height:460px)]:h-8 [@media(max-height:460px)]:min-w-[32px] [@media(max-height:460px)]:min-h-[32px] rounded-lg border border-white/[0.1] bg-[#0B0F18] text-[#CBD5E1] active:bg-[#161D2E] text-xs font-semibold inline-flex items-center justify-center shrink-0 cursor-pointer"
                }
              >
                <span aria-hidden="true">{isDownscroll ? "↓" : "↑"}</span>
                <span className="sr-only">{isDownscroll ? "Down" : "Up"}</span>
              </button>
            )}

            <div className="inline-flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  onToggleMute();
                }}
                aria-label={isMuted ? "Unmute audio" : "Mute audio"}
                aria-pressed={isMuted}
                aria-keyshortcuts="Shift+M"
                title={
                  isMuted ? "Unmute audio (Shift+M)" : "Mute audio (Shift+M)"
                }
                className={
                  isMuted
                    ? "w-10 h-10 [@media(max-height:460px)]:w-8 [@media(max-height:460px)]:h-8 rounded-lg border border-[#38BDF8]/50 bg-[#38BDF8]/12 text-[#7DD3FC] inline-flex items-center justify-center shrink-0 cursor-pointer"
                    : "w-10 h-10 [@media(max-height:460px)]:w-8 [@media(max-height:460px)]:h-8 rounded-lg border border-white/[0.1] bg-[#0B0F18] text-[#CBD5E1] active:bg-[#161D2E] inline-flex items-center justify-center shrink-0 cursor-pointer"
                }
              >
                {muteIcon}
              </button>
              {showVolumeSlider && (
                <div className="hidden min-[440px]:flex items-center w-14 min-w-0">
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={displayedVolume}
                    onChange={onVolumeChange}
                    onPointerUp={(e) => e.currentTarget.blur()}
                    aria-label="Audio volume"
                    aria-valuetext={`${volumePct}%`}
                    title={`Volume: ${volumePct}%`}
                    style={{
                      background: `linear-gradient(to right, #CBD5E1 0%, #CBD5E1 ${volumePct}%, rgba(255,255,255,0.14) ${volumePct}%, rgba(255,255,255,0.14) 100%)`,
                    }}
                    className="sc-volume-range w-full min-w-0 h-1 rounded-full cursor-pointer"
                  />
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* DESKTOP / TABLET LAYOUT (>= 640px): ONE single unified h-8 bar maximizing playfield height */}
      <div className="hidden sm:block">
        <div className="max-w-5xl mx-auto pl-[max(0.75rem,env(safe-area-inset-left))] lg:pl-[max(1.25rem,env(safe-area-inset-left))] pr-[max(0.75rem,env(safe-area-inset-right))] lg:pr-[max(1.25rem,env(safe-area-inset-right))] pb-2 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5 min-w-0 flex-1">
            <button
              type="button"
              onClick={(e) => {
                e.currentTarget.blur();
                onExit();
              }}
              aria-label={exitLabel}
              className="h-8 px-2 rounded-lg border border-white/[0.12] bg-white/[0.04] text-[#E2E8F0] hover:bg-white/[0.08] text-xs font-semibold inline-flex items-center gap-1 shrink-0 cursor-pointer"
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
              <span>Exit</span>
              <kbd className="hidden lg:inline-block ml-0.5 px-1 py-0.5 rounded bg-white/10 border border-white/15 text-[10px] sc-mono text-[#CBD5E1] leading-none">
                Esc
              </kbd>
            </button>
            {canSwitchTrack && tracks && onSelectTrack ? (
              <TrackSwitcherMenu
                tracks={tracks}
                activeTrackId={activeTrackId}
                isPlaying={isPlaying}
                onSelectTrack={onSelectTrack}
              />
            ) : (
              <span className="text-xs font-semibold text-[#F8FAFC] truncate">
                {title}
              </span>
            )}
            <div className="w-[144px] md:w-[152px] shrink-0">
              <DifficultySwitcherMenu
                charts={charts}
                activeDifficulty={activeDifficulty}
                isPlaying={isPlaying}
                size="compact"
                onSelectDifficulty={onSelectDifficulty}
              />
            </div>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {/* Chart display group: Speed + Scroll Direction adjacent, uniform h-8 */}
            <div
              className="inline-flex items-center h-8 rounded-lg bg-[#0B0F18] border border-white/[0.1] text-[11px] sc-mono overflow-hidden"
              role="group"
              aria-label="Scroll speed"
            >
              <button
                type="button"
                disabled={speed <= MIN_SPEED}
                onClick={(e) => {
                  if (e.detail > 0) e.currentTarget.blur();
                  onStepSpeed(-SPEED_STEP);
                }}
                aria-label="Decrease scroll speed"
                className="w-6 h-full inline-flex items-center justify-center text-[#CBD5E1] hover:bg-[#161D2E] disabled:opacity-35 cursor-pointer"
              >
                <svg
                  width="10"
                  height="10"
                  viewBox="0 0 12 12"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  aria-hidden="true"
                >
                  <line x1="2.5" y1="6" x2="9.5" y2="6" />
                </svg>
              </button>
              <span
                aria-live="polite"
                className="w-10 text-center inline-flex items-center justify-center h-full leading-none text-[#60A5FA] font-semibold select-none"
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
                className="w-6 h-full inline-flex items-center justify-center text-[#CBD5E1] hover:bg-[#161D2E] disabled:opacity-35 cursor-pointer"
              >
                <svg
                  width="10"
                  height="10"
                  viewBox="0 0 12 12"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.8"
                  strokeLinecap="round"
                  aria-hidden="true"
                >
                  <line x1="2.5" y1="6" x2="9.5" y2="6" />
                  <line x1="6" y1="2.5" x2="6" y2="9.5" />
                </svg>
              </button>
            </div>

            {onToggleScrollDirection && (
              <button
                type="button"
                aria-pressed={isDownscroll}
                aria-label={scrollDirAriaLabel}
                title={
                  isDownscroll ? "Switch to Upscroll" : "Switch to Downscroll"
                }
                onClick={(e) => {
                  e.currentTarget.blur();
                  onToggleScrollDirection();
                }}
                className={
                  isDownscroll
                    ? "w-[58px] md:w-[64px] h-8 min-h-[32px] rounded-lg border border-[#38BDF8]/55 bg-[#38BDF8]/12 text-[#7DD3FC] hover:border-[#38BDF8] text-[11px] font-semibold whitespace-nowrap inline-flex items-center justify-center gap-1 shrink-0 cursor-pointer"
                    : "w-[58px] md:w-[64px] h-8 min-h-[32px] rounded-lg border border-white/[0.1] bg-[#0B0F18] text-[#CBD5E1] hover:text-[#F8FAFC] hover:border-[#38BDF8]/50 text-[11px] font-semibold whitespace-nowrap inline-flex items-center justify-center gap-1 shrink-0 cursor-pointer"
                }
              >
                <span aria-hidden="true">{isDownscroll ? "↓" : "↑"}</span>
                <span>{isDownscroll ? "Down" : "Up"}</span>
              </button>
            )}

            <div
              className="hidden md:block w-px h-4 bg-white/[0.1] mx-0.5 shrink-0"
              aria-hidden="true"
            />

            {/* Audio group */}
            {showVolumeSlider ? (
              <div className="inline-flex items-center h-8 rounded-lg border border-white/[0.1] bg-[#0B0F18] lg:pr-2 gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={(e) => {
                    e.currentTarget.blur();
                    onToggleMute();
                  }}
                  aria-label={isMuted ? "Unmute audio" : "Mute audio"}
                  aria-pressed={isMuted}
                  aria-keyshortcuts="Shift+M"
                  title={
                    isMuted ? "Unmute audio (Shift+M)" : "Mute audio (Shift+M)"
                  }
                  className={
                    isMuted
                      ? "w-8 h-full rounded-lg lg:rounded-r-none bg-[#38BDF8]/12 text-[#7DD3FC] inline-flex items-center justify-center shrink-0 cursor-pointer"
                      : "w-8 h-full rounded-lg lg:rounded-r-none text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.06] inline-flex items-center justify-center shrink-0 cursor-pointer"
                  }
                >
                  {muteIcon}
                </button>
                <div className="hidden lg:flex items-center w-14 xl:w-16 min-w-0">
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    value={displayedVolume}
                    onChange={onVolumeChange}
                    onPointerUp={(e) => e.currentTarget.blur()}
                    aria-label="Audio volume"
                    aria-valuetext={`${volumePct}%`}
                    title={`Volume: ${volumePct}%`}
                    style={{
                      background: `linear-gradient(to right, #CBD5E1 0%, #CBD5E1 ${volumePct}%, rgba(255,255,255,0.14) ${volumePct}%, rgba(255,255,255,0.14) 100%)`,
                    }}
                    className="sc-volume-range w-full min-w-0 h-1 rounded-full cursor-pointer"
                  />
                </div>
              </div>
            ) : (
              <button
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  onToggleMute();
                }}
                aria-label={isMuted ? "Unmute audio" : "Mute audio"}
                aria-pressed={isMuted}
                aria-keyshortcuts="Shift+M"
                title={
                  isMuted ? "Unmute audio (Shift+M)" : "Mute audio (Shift+M)"
                }
                className={
                  isMuted
                    ? "w-8 h-8 rounded-lg border border-[#38BDF8]/50 bg-[#38BDF8]/12 text-[#7DD3FC] inline-flex items-center justify-center shrink-0 cursor-pointer"
                    : "w-8 h-8 rounded-lg border border-white/[0.1] bg-[#0B0F18] text-[#CBD5E1] hover:text-[#F8FAFC] inline-flex items-center justify-center shrink-0 cursor-pointer"
                }
              >
                {muteIcon}
              </button>
            )}

            {/* Help & Transport group */}
            <ControlsHelpButton
              isPlaying={isPlaying}
              inFullStage
              exitLabel={exitLabel}
              size="stage"
            />

            {currentTime > 0.25 && (
              <button
                type="button"
                onClick={(e) => {
                  e.currentTarget.blur();
                  onRestart();
                }}
                aria-label="Restart song"
                aria-keyshortcuts="Shift+R"
                title="Restart song (Shift+R)"
                className="w-8 h-8 rounded-lg border border-white/[0.1] bg-[#0B0F18] text-[#CBD5E1] hover:text-[#F8FAFC] inline-flex items-center justify-center shrink-0 cursor-pointer"
              >
                {restartIcon}
              </button>
            )}

            <button
              type="button"
              onClick={(e) => {
                e.currentTarget.blur();
                onTogglePlayback();
              }}
              aria-label={playAriaLabel}
              className="btn-accent w-8 h-8 rounded-lg inline-flex items-center justify-center shrink-0 cursor-pointer"
            >
              {playPauseIcon}
            </button>
          </div>
        </div>
      </div>

      {/* Row 3: Non-interactive slim song progress indicator (GPU-composited at 60/120Hz, zero CSS transition lurch) */}
      <div
        className="w-full h-[3px] bg-white/[0.08] overflow-hidden pointer-events-none"
        role="progressbar"
        aria-label="Song progress"
        aria-valuemin={0}
        aria-valuemax={maxSec}
        aria-valuenow={clampedNow}
      >
        <div
          ref={progressFillRef}
          className="w-full h-full bg-[#38BDF8] origin-left [transform:scaleX(0)] will-change-transform"
        />
      </div>
    </div>
  );
}
