import { ControlsHelpButton } from "./ControlsHelpButton";
import { TrackSwitcherMenu } from "./TrackSwitcherMenu";
import {
  type ChartTrackOption,
  DIFFICULTY_STYLES,
  formatSpeed,
  MAX_SPEED,
  MIN_SPEED,
  MOBILE_DIFF_LABELS,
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
  isPlaying: boolean;
  isMuted: boolean;
  currentTime: number;
  totalSec: number;
  exitLabel?: string;
  onExit: () => void;
  onSelectDifficulty: (difficulty: DifficultyName) => void;
  onStepSpeed: (delta: number) => void;
  onToggleMute: () => void;
  onRestart: () => void;
  onTogglePlayback: () => void;
}

/**
 * Top safe-zone control bar for the full-viewport Play Along stage (mobile & desktop full height).
 * Keeps Exit, Speed, Mute, Restart, Pause, Difficulty, and progress strictly
 * ABOVE the playfield so rapid bottom taps can never mis-tap controls.
 */
export function MobilePlayTopBar({
  title,
  tracks,
  activeTrackId,
  onSelectTrack,
  charts,
  activeDifficulty,
  speed,
  isPlaying,
  isMuted,
  currentTime,
  totalSec,
  exitLabel = "Exit Play Along",
  onExit,
  onSelectDifficulty,
  onStepSpeed,
  onToggleMute,
  onRestart,
  onTogglePlayback,
}: MobilePlayTopBarProps) {
  const canSwitchTrack = Boolean(tracks && tracks.length > 1 && onSelectTrack);
  const maxSec = Math.max(1, Math.round(totalSec));
  const clampedNow = Math.min(maxSec, Math.max(0, Math.round(currentTime)));
  const progressPct =
    totalSec > 0
      ? Math.min(100, Math.max(0, (currentTime / totalSec) * 100))
      : 0;

  return (
    <div
      className="relative z-30 shrink-0 bg-[#090D16]/95 border-b border-white/[0.09] pt-[max(0.5rem,env(safe-area-inset-top))] [@media(max-height:460px)]:pt-[max(0.25rem,env(safe-area-inset-top))]"
      style={{ touchAction: "manipulation" }}
    >
      {/* Row 1: Exit · Track Switcher · Speed · Mute · Restart · Pause/Play */}
      <div className="max-w-5xl mx-auto pl-[max(0.625rem,env(safe-area-inset-left))] pr-[max(0.625rem,env(safe-area-inset-right))] sm:pl-[max(1.25rem,env(safe-area-inset-left))] sm:pr-[max(1.25rem,env(safe-area-inset-right))] pb-1.5 [@media(max-height:460px)]:pb-1 flex items-center justify-between gap-1.5">
        <div className="flex items-center gap-1.5 min-w-0 flex-1">
          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onExit();
            }}
            aria-label={exitLabel}
            className="h-8 w-8 min-[380px]:w-auto min-[380px]:px-2 rounded-lg border border-white/[0.12] bg-white/[0.04] text-[#E2E8F0] active:bg-white/[0.1] text-xs font-semibold inline-flex items-center justify-center gap-1 shrink-0 cursor-pointer"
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
            <span className="max-[379px]:sr-only">Exit</span>
            <kbd className="hidden sm:inline-block ml-0.5 px-1 py-0.5 rounded bg-white/10 border border-white/15 text-[10px] sc-mono text-[#CBD5E1] leading-none">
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
        </div>

        <div className="flex items-center gap-1 shrink-0">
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
              className="w-5 min-[380px]:w-6 h-full text-[#CBD5E1] active:bg-[#161D2E] disabled:opacity-35 cursor-pointer"
            >
              −
            </button>
            <span
              aria-live="polite"
              className="w-9 min-[380px]:w-10 text-center text-[#60A5FA] font-semibold select-none"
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
              className="w-5 min-[380px]:w-6 h-full text-[#CBD5E1] active:bg-[#161D2E] disabled:opacity-35 cursor-pointer"
            >
              +
            </button>
          </div>

          <ControlsHelpButton
            isPlaying={isPlaying}
            inFullStage
            exitLabel={exitLabel}
            size="stage"
          />

          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onToggleMute();
            }}
            aria-label={isMuted ? "Unmute audio" : "Mute audio"}
            aria-pressed={isMuted}
            aria-keyshortcuts="Shift+M"
            title={isMuted ? "Unmute audio (Shift+M)" : "Mute audio (Shift+M)"}
            className={
              isMuted
                ? "w-7 min-[380px]:w-8 h-8 rounded-lg border border-[#38BDF8]/50 bg-[#38BDF8]/12 text-[#7DD3FC] inline-flex items-center justify-center shrink-0 cursor-pointer"
                : "w-7 min-[380px]:w-8 h-8 rounded-lg border border-white/[0.1] bg-[#0B0F18] text-[#CBD5E1] inline-flex items-center justify-center shrink-0 cursor-pointer"
            }
          >
            {isMuted ? (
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
              className="w-7 min-[380px]:w-8 h-8 rounded-lg border border-white/[0.1] bg-[#0B0F18] text-[#CBD5E1] hover:text-[#F8FAFC] inline-flex items-center justify-center shrink-0 cursor-pointer"
            >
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
            </button>
          )}

          <button
            type="button"
            onClick={(e) => {
              e.currentTarget.blur();
              onTogglePlayback();
            }}
            aria-label={
              isPlaying
                ? "Pause song"
                : currentTime > 0.25
                  ? "Resume song"
                  : "Start Play Along"
            }
            className="btn-accent w-8 h-8 rounded-lg inline-flex items-center justify-center shrink-0 cursor-pointer"
          >
            {isPlaying ? (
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
            )}
          </button>
        </div>
      </div>

      {/* Row 2: Compact 5-column Difficulty strip safely at top */}
      <div className="pl-[max(0.625rem,env(safe-area-inset-left))] pr-[max(0.625rem,env(safe-area-inset-right))] sm:pl-[max(1rem,env(safe-area-inset-left))] sm:pr-[max(1rem,env(safe-area-inset-right))] pb-1.5 [@media(max-height:460px)]:pb-1 max-w-2xl mx-auto grid grid-cols-5 gap-1 sm:gap-1.5 text-[11px] sm:text-xs">
        {charts.map((c) => {
          const active = c.difficulty === activeDifficulty;
          const style = DIFFICULTY_STYLES[c.difficulty];
          return (
            <button
              key={c.difficulty}
              type="button"
              aria-pressed={active}
              onClick={(e) => {
                e.currentTarget.blur();
                onSelectDifficulty(c.difficulty);
              }}
              className={
                active
                  ? `py-1 rounded-md border ${style.active} font-semibold text-center transition cursor-pointer`
                  : `py-1 rounded-md border border-[#1F293B] bg-[#0B0F18] text-[#94A3B8] hover:text-[#E2E8F0] text-center transition cursor-pointer`
              }
            >
              <span className="sm:hidden">{MOBILE_DIFF_LABELS[c.difficulty]}</span>
              <span className="hidden sm:inline">{c.difficulty}</span>
            </button>
          );
        })}
      </div>

      {/* Row 3: Non-interactive slim song progress indicator (cannot be mis-tapped) */}
      <div
        className="w-full h-[3px] bg-white/[0.08] overflow-hidden pointer-events-none"
        role="progressbar"
        aria-label="Song progress"
        aria-valuemin={0}
        aria-valuemax={maxSec}
        aria-valuenow={clampedNow}
      >
        <div
          className="h-full bg-[#38BDF8] transition-[width] duration-150"
          style={{ width: `${progressPct}%` }}
        />
      </div>
    </div>
  );
}
