import { DIFF_TONAL_TEXT } from "@chart/chartConstants";
import type { DifficultyName } from "@chart/SmParser";
import { PauseIcon } from "../components/Icons";

export interface PlayAlongHudProps {
  songTitle: string;
  activeDifficulty: DifficultyName;
  activeMeter: number;
  autoplay: boolean;
  hudAccuracy: number | null;
  progressPct: number;
  onPause: () => void;
}

/**
 * Zen 1-Row Mobile Play HUD:
 * - Top-Left: Live Accuracy % (clamped [0, 100], sr-only context) or Autoplay badge.
 * - Center: Single-line title + separated tonal Difficulty & mono Lv N.
 * - Top-Right: 44x44px Pause button with pointer-only blur().
 * - Bottom edge: 2px GPU-composited cyan progress hairline (scaleX).
 */
export function PlayAlongHud({
  songTitle,
  activeDifficulty,
  activeMeter,
  autoplay,
  hudAccuracy,
  progressPct,
  onPause,
}: PlayAlongHudProps) {
  const hasAccuracy = hudAccuracy !== null && Number.isFinite(hudAccuracy);
  const clampedAcc = hasAccuracy
    ? Math.max(0, Math.min(100, hudAccuracy))
    : null;
  const accText = clampedAcc !== null ? `${clampedAcc.toFixed(1)}%` : "--.-%";
  const safePct = Number.isFinite(progressPct)
    ? Math.max(0, Math.min(100, progressPct))
    : 0;
  const roundedPct = Math.round(safePct);

  return (
    <header className="relative z-20 shrink-0 bg-[#06080C]/92 border-b border-white/[0.08]">
      <div className="sc-safe-top-bar" aria-hidden="true" />
      <div className="relative">
        <div className="min-h-[52px] px-3 py-1.5 flex items-center gap-2.5">
          {/* Top-Left: Accuracy % or unmistakable Autoplay pill badge */}
          <div className="min-w-[68px] shrink-0 text-left sc-mono tabular-nums">
            {autoplay ? (
              <span className="inline-flex items-center px-2 py-1 rounded-lg bg-[#38BDF8]/15 border border-[#38BDF8]/40 text-[12px] font-sans font-semibold text-[#7DD3FC] leading-none">
                Autoplay
              </span>
            ) : (
              <div className="leading-none">
                <span className="sr-only">
                  {hasAccuracy ? `Accuracy ${accText}` : "Accuracy pending"}
                </span>
                <span
                  aria-hidden="true"
                  className={`text-[15px] font-bold leading-none ${
                    hasAccuracy ? "text-[#F8FAFC]" : "text-[#94A3B8]"
                  }`}
                >
                  {accText}
                </span>
              </div>
            )}
          </div>

          {/* Center: Single-line Title + real tonal Difficulty & mono Lv N (never overwritten by Autoplay) */}
          <div className="min-w-0 flex-1 flex flex-col items-center justify-center">
            <span className="text-[13px] font-semibold text-[#F8FAFC] truncate max-w-full leading-tight">
              {songTitle}
            </span>
            <div className="mt-1 inline-flex items-center gap-1.5 leading-none">
              <span
                className={`text-[12px] font-semibold ${DIFF_TONAL_TEXT[activeDifficulty]}`}
              >
                {activeDifficulty}
              </span>
              <span className="px-1.5 py-0.5 rounded bg-[#131927] border border-white/[0.08] text-[12px] font-semibold sc-mono tabular-nums text-[#F8FAFC]">
                Lv {activeMeter}
              </span>
            </div>
          </div>

          {/* Top-Right: 44x44px Pause */}
          <button
            type="button"
            onClick={(e) => {
              if (e.detail > 0) e.currentTarget.blur();
              onPause();
            }}
            aria-label="Pause game"
            className="w-11 h-11 shrink-0 rounded-xl bg-white/[0.05] border border-white/[0.1] text-[#F8FAFC] inline-flex items-center justify-center cursor-pointer active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <PauseIcon />
          </button>
        </div>

        {/* 2px GPU-composited cyan progress hairline */}
        <div
          role="progressbar"
          aria-valuenow={roundedPct}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuetext={`${roundedPct}%`}
          aria-label="Song progress"
          className="h-[2px] w-full bg-white/[0.08] overflow-hidden"
        >
          <div
            className="h-full w-full bg-[#38BDF8] origin-left will-change-transform"
            style={{ transform: `scaleX(${safePct / 100})` }}
          />
        </div>
      </div>
    </header>
  );
}

export interface PlayAlongCountdownOverlayProps {
  mode: "start-countdown" | "countdown";
  countdownNum: number;
}

export function PlayAlongCountdownOverlay({
  mode,
  countdownNum,
}: PlayAlongCountdownOverlayProps) {
  return (
    <div
      aria-live="assertive"
      aria-atomic="true"
      className="absolute inset-0 flex flex-col items-center justify-center bg-[#06080C]/35 pointer-events-none"
    >
      <span className="text-[14px] font-semibold tracking-wide text-[#7DD3FC] drop-shadow-[0_2px_8px_rgba(6,8,12,0.9)]">
        {mode === "start-countdown" ? "Get ready" : "Resuming"}
      </span>
      <div
        key={countdownNum}
        className="sc-countdown-pop mt-1 text-[88px] font-black leading-none text-[#F8FAFC] sc-mono tabular-nums drop-shadow-[0_0_24px_rgba(56,189,248,0.75)]"
      >
        {countdownNum}
      </div>
    </div>
  );
}
