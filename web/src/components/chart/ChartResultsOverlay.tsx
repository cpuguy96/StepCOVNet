import { useEffect, useMemo, useState } from "react";
import { DifficultyStepper } from "./DifficultyStepper";
import { DifficultyStrip } from "./DifficultyStrip";
import {
  computeTimingBreakdown,
  DIFF_DOT_COLORS,
  DIFF_TONAL_TEXT,
  formatMissDetail,
  formatPlainTimingSummary,
  type DifficultyChoice,
} from "./chartConstants";
import type { GameSummary, LetterGrade } from "./GameEngine";
import type { DifficultyName } from "./SmParser";

export interface ChartResultsOverlayProps {
  title: string;
  difficulty?: DifficultyName;
  meter?: number;
  resultsSummary: GameSummary;
  downloading: boolean;
  fullStage?: boolean;
  /** True when rendered inline inside the compact homepage StudioWidget (~520px). */
  compactInline?: boolean;
  /** Hide inner Export when outer inline chrome (StudioWidget header / Studio sidebar) already owns Export. */
  hideExport?: boolean;
  /** Optional tooltip override for Export button (defaults to ZIP StepMania folder). */
  exportTitle?: string;
  /** True on coarse/mobile viewports (<640px). */
  isMobile?: boolean;
  /** Initial expanded state of the mobile Timing details accordion (defaults to false). */
  initialTimingOpen?: boolean;
  exitLabel?: string;
  availableDifficulties?: ReadonlyArray<DifficultyChoice>;
  nextDifficulty?: { difficulty: DifficultyName; meter: number } | null;
  nextTrackTitle?: string | null;
  onExit?: () => void;
  onEnterFullScreen?: () => void;
  onExitFullHeight?: () => void;
  onPlayAgain: () => void;
  onDownloadZip: () => void;
  onSelectNextDifficulty?: (difficulty: DifficultyName) => void;
  onSelectNextTrack?: () => void;
}

const GRADE_THEME: Record<
  LetterGrade,
  {
    stroke: string;
    text: string;
  }
> = {
  S: { stroke: "#38BDF8", text: "text-[#38BDF8]" },
  A: { stroke: "#10B981", text: "text-[#34D399]" },
  B: { stroke: "#60A5FA", text: "text-[#60A5FA]" },
  C: { stroke: "#F59E0B", text: "text-[#FBBF24]" },
  D: { stroke: "#FF3B5C", text: "text-[#FF6B84]" },
};

const TIMING_TONE_CLS: Record<
  "emerald" | "cyan" | "amber" | "muted",
  string
> = {
  emerald: "text-[#34D399]",
  cyan: "text-[#7DD3FC]",
  amber: "text-[#FBBF24]",
  muted: "text-[#94A3B8]",
};

/**
 * Unified Cross-Platform Results Overlay respecting Spatial Continuity ("Stay Where You Played"):
 * - Mobile: frameless vertical stack + expandable plain-English Timing details + silent DifficultyStepper.
 * - Desktop Inline (StudioWidget): compact scroll-safe card inside StudioWidget (never hijacks homepage).
 * - Desktop Full-Screen / Desktop Studio Right Stage: balanced 2-column landscape layout + 1-click DifficultyStrip.
 *
 * Uses monotonic tokens.css judgment ramp (Cyan -> Emerald -> Amber -> Slate -> Crimson),
 * crisp neutral #F8FAFC counts, neutral outline ring Holds, and silent difficulty pickers.
 */
export function ChartResultsOverlay({
  title,
  difficulty,
  meter,
  resultsSummary,
  downloading,
  fullStage = false,
  compactInline = false,
  hideExport = false,
  exportTitle = "Export this song & chart folder (.zip) for StepMania",
  isMobile = false,
  initialTimingOpen = false,
  exitLabel = "Back",
  availableDifficulties,
  nextTrackTitle,
  onExit,
  onEnterFullScreen,
  onExitFullHeight,
  onPlayAgain,
  onDownloadZip,
  onSelectNextDifficulty,
  onSelectNextTrack,
}: ChartResultsOverlayProps) {
  const [pickedDiff, setPickedDiff] = useState<DifficultyName | undefined>(
    difficulty,
  );
  const [timingOpen, setTimingOpen] = useState(initialTimingOpen);

  useEffect(() => {
    setPickedDiff(difficulty);
  }, [difficulty]);

  const { counts } = resultsSummary;
  const theme = GRADE_THEME[resultsSummary.grade];

  const allMarvelous =
    resultsSummary.fullCombo &&
    counts.perfect === 0 &&
    counts.great === 0 &&
    counts.good === 0;
  const allPerfect =
    resultsSummary.fullCombo && counts.great === 0 && counts.good === 0;

  const clearBadge = allMarvelous
    ? { label: "All Marvelous", cls: "bg-[#38BDF8]/15 text-[#7DD3FC]" }
    : allPerfect
      ? { label: "All Perfect", cls: "bg-[#10B981]/15 text-[#34D399]" }
      : resultsSummary.fullCombo
        ? { label: "Full Combo", cls: "bg-[#10B981]/15 text-[#34D399]" }
        : null;

  const ringRadius = 29;
  const ringCircumference = 2 * Math.PI * ringRadius;
  const rawAcc = Number.isFinite(resultsSummary.accuracyPct)
    ? resultsSummary.accuracyPct
    : 0;
  const clampedAcc = Math.min(100, Math.max(0, rawAcc));
  const ringOffset = ringCircumference * (1 - clampedAcc / 100);

  const breakdown = computeTimingBreakdown(resultsSummary);
  const tapTotal = breakdown.judgedTotal;
  const holdTotal = resultsSummary.holdOkCount + resultsSummary.holdNgCount;
  const missTooltip = formatMissDetail(
    breakdown.missedNotes,
    breakdown.extraTaps,
  );

  const timing = formatPlainTimingSummary(resultsSummary.meanOffsetMs);
  const charts = useMemo(
    () => availableDifficulties ?? [],
    [availableDifficulties],
  );
  const activePick = pickedDiff ?? difficulty;
  const isSameAsPlayed = !activePick || activePick === difficulty;
  const showDiffSelector = Boolean(charts.length > 1 && onSelectNextDifficulty);
  const showNextTrack = Boolean(nextTrackTitle && onSelectNextTrack);

  // Monotonic tokens.css judgment ramp with crisp neutral #F8FAFC counts
  const judgmentRows = [
    { label: "Marvelous", count: breakdown.counts.marvelous, dotColor: "bg-[#38BDF8]" },
    { label: "Perfect", count: breakdown.counts.perfect, dotColor: "bg-[#10B981]" },
    { label: "Great", count: breakdown.counts.great, dotColor: "bg-[#F59E0B]" },
    { label: "Good", count: breakdown.counts.good, dotColor: "bg-[#64748B]" },
    { label: "Miss", count: breakdown.counts.miss, dotColor: "bg-[#FF3B5C]" },
  ] as const;

  const handleLaunch = () => {
    if (!isSameAsPlayed && activePick && onSelectNextDifficulty) {
      onSelectNextDifficulty(activePick);
      return;
    }
    onPlayAgain();
  };

  // Keyboard navigation on desktop Results: ArrowLeft/ArrowRight cycle difficulty, Space launches
  useEffect(() => {
    if (isMobile) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      const onInteractive = Boolean(
        (e.target as HTMLElement | null)?.closest?.("button, a, [role='button']"),
      );
      if (onInteractive) return;
      if (
        (e.code === "ArrowLeft" || e.code === "ArrowRight") &&
        showDiffSelector &&
        charts.length > 1
      ) {
        e.preventDefault();
        const curIdx = Math.max(
          0,
          charts.findIndex((c) => c.difficulty === activePick),
        );
        const nextIdx = Math.max(
          0,
          Math.min(charts.length - 1, curIdx + (e.code === "ArrowRight" ? 1 : -1)),
        );
        setPickedDiff(charts[nextIdx].difficulty);
      } else if (e.code === "Space") {
        e.preventDefault();
        e.stopPropagation();
        if (!isSameAsPlayed && activePick && onSelectNextDifficulty) {
          onSelectNextDifficulty(activePick);
        } else {
          onPlayAgain();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [
    activePick,
    charts,
    isMobile,
    isSameAsPlayed,
    onPlayAgain,
    onSelectNextDifficulty,
    showDiffSelector,
  ]);

  const exportIcon = (
    <svg
      width="14"
      height="14"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2.1"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
      <polyline points="7 10 12 15 17 10" />
      <line x1="12" y1="15" x2="12" y2="3" />
    </svg>
  );

  const timingBreakdownBlock =
    breakdown.timingTotal > 0 ? (
      <>
        <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1 text-xs sc-mono tabular-nums">
          <span className="text-[#7DD3FC] whitespace-nowrap">
            Early {breakdown.earlyCount}
          </span>
          <span className="text-[#34D399] whitespace-nowrap">
            On beat {breakdown.onBeatCount}
          </span>
          <span className="text-[#FBBF24] whitespace-nowrap">
            Late {breakdown.lateCount}
          </span>
        </div>
        <div
          aria-hidden="true"
          className="h-[3px] rounded-full overflow-hidden flex bg-white/[0.08]"
        >
          {breakdown.earlyCount > 0 && (
            <div
              className="h-full bg-[#38BDF8]"
              style={{ width: `${breakdown.earlyPct}%` }}
            />
          )}
          {breakdown.onBeatCount > 0 && (
            <div
              className="h-full bg-[#10B981]"
              style={{ width: `${breakdown.onBeatPct}%` }}
            />
          )}
          {breakdown.lateCount > 0 && (
            <div
              className="h-full bg-[#F59E0B]"
              style={{ width: `${breakdown.latePct}%` }}
            />
          )}
        </div>
      </>
    ) : null;

  const judgmentBlock = (
    <div className="space-y-3">
      {tapTotal > 0 && (
        <div
          aria-hidden="true"
          className="w-full h-1.5 rounded-full bg-white/[0.06] overflow-hidden flex gap-[1px]"
        >
          {judgmentRows.map((row) =>
            row.count > 0 ? (
              <div
                key={row.label}
                className={`h-full ${row.dotColor}`}
                style={{ width: `${(row.count / tapTotal) * 100}%` }}
              />
            ) : null,
          )}
        </div>
      )}

      <div className="grid grid-cols-2 gap-x-6 gap-y-2 text-xs">
        {judgmentRows.map((row) => (
          <div
            key={row.label}
            title={row.label === "Miss" ? missTooltip : undefined}
            className="flex items-center justify-between gap-2"
          >
            <span className="flex items-center gap-2 text-[#CBD5E1]">
              <span
                className={`w-1.5 h-1.5 rounded-full shrink-0 ${row.dotColor}`}
                aria-hidden="true"
              />
              <span>{row.label}</span>
            </span>
            <span className="sc-mono tabular-nums font-semibold text-[#F8FAFC]">
              {row.count}
              {row.label === "Miss" && missTooltip && (
                <span className="sr-only"> ({missTooltip})</span>
              )}
            </span>
          </div>
        ))}

        <div className="flex items-center justify-between gap-2">
          <span className="flex items-center gap-2 text-[#CBD5E1]">
            <span
              className="w-1.5 h-1.5 rounded-full shrink-0 border border-[#94A3B8]/80"
              aria-hidden="true"
            />
            <span>{holdTotal > 0 ? "Holds" : "Notes Hit"}</span>
          </span>
          {holdTotal > 0 ? (
            <span className="sc-mono tabular-nums font-semibold text-[#F8FAFC] whitespace-nowrap">
              {resultsSummary.holdOkCount} OK
              {resultsSummary.holdNgCount > 0 && (
                <span className="text-[#FF8FA3] ml-1">
                  {resultsSummary.holdNgCount} NG
                </span>
              )}
            </span>
          ) : (
            <span className="sc-mono tabular-nums font-semibold text-[#F8FAFC] whitespace-nowrap">
              {breakdown.notesHit}
              <span className="text-[#94A3B8] font-normal">
                {" "}
                / {breakdown.totalNotes}
              </span>
            </span>
          )}
        </div>
      </div>
    </div>
  );

  const gradeRing = (sizePx: number, fontCls: string) => (
    <div
      role="img"
      style={{ width: sizePx, height: sizePx }}
      className="relative shrink-0 flex items-center justify-center"
      aria-label={`Grade ${resultsSummary.grade}, ${clampedAcc.toFixed(1)} percent accuracy`}
    >
      <svg
        viewBox="0 0 72 72"
        className="w-full h-full -rotate-90"
        aria-hidden="true"
      >
        <circle
          cx="36"
          cy="36"
          r={ringRadius}
          fill="none"
          stroke="rgba(255, 255, 255, 0.1)"
          strokeWidth="4.5"
        />
        <circle
          cx="36"
          cy="36"
          r={ringRadius}
          fill="none"
          stroke={theme.stroke}
          strokeWidth="4.5"
          strokeLinecap="round"
          strokeDasharray={ringCircumference}
          strokeDashoffset={ringOffset}
        />
      </svg>
      <span
        aria-hidden="true"
        className={`absolute inset-0 flex items-center justify-center ${fontCls} font-black sc-mono leading-none ${theme.text}`}
      >
        {resultsSummary.grade}
      </span>
    </div>
  );

  // 1. COMPACT INLINE DESKTOP RESULTS (inside homepage StudioWidget — never hijacks homepage)
  if (compactInline && !fullStage && !isMobile) {
    return (
      <div
        role="region"
        aria-label="Chart completion results"
        className="absolute inset-0 z-20 bg-[#06080C] flex flex-col overflow-hidden"
      >
        <header className="shrink-0 flex items-center justify-between gap-2 px-4 pt-3 pb-1">
          {onExit ? (
            <button
              type="button"
              onClick={onExit}
              aria-label={exitLabel}
              title="Back (Esc)"
              className="h-8 px-2 -ml-2 rounded-lg inline-flex items-center gap-1.5 text-xs font-medium text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.06] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
                <polyline points="15 18 9 12 15 6" />
              </svg>
              <span>Back</span>
              <kbd className="px-1.5 py-0.5 rounded bg-white/[0.06] text-xs sc-mono text-[#94A3B8] leading-none">
                Esc
              </kbd>
            </button>
          ) : (
            <span />
          )}

          <div className="flex items-center gap-1">
            {!hideExport && (
              <button
                type="button"
                disabled={downloading}
                onClick={onDownloadZip}
                title={exportTitle}
                className="h-8 px-2 rounded-lg inline-flex items-center gap-1.5 text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] cursor-pointer disabled:opacity-50 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                {exportIcon}
                <span>{downloading ? "Exporting…" : "Export"}</span>
              </button>
            )}
            {onEnterFullScreen && (
              <button
                type="button"
                onClick={onEnterFullScreen}
                aria-label="Full screen results"
                title="Full screen"
                className="w-8 h-8 -mr-2 rounded-lg inline-flex items-center justify-center text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.1"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <polyline points="15 3 21 3 21 9" />
                  <polyline points="9 21 3 21 3 15" />
                  <line x1="21" y1="3" x2="14" y2="10" />
                  <line x1="3" y1="21" x2="10" y2="14" />
                </svg>
              </button>
            )}
          </div>
        </header>

        <div className="flex-1 min-h-0 overflow-y-auto p-4 space-y-4">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0 space-y-1">
              {clearBadge && (
                <span
                  className={`inline-block px-2 py-0.5 rounded-md text-xs font-semibold leading-tight ${clearBadge.cls}`}
                >
                  {clearBadge.label}
                </span>
              )}
              <h3 className="text-base font-bold text-[#F8FAFC] leading-snug [text-wrap:balance] line-clamp-2">
                {title}
              </h3>
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                {difficulty && (
                  <span className="inline-flex items-center gap-1.5 text-xs">
                    <span
                      className={`w-1.5 h-1.5 rounded-full shrink-0 ${DIFF_DOT_COLORS[difficulty]}`}
                      aria-hidden="true"
                    />
                    <span className={`font-semibold ${DIFF_TONAL_TEXT[difficulty]}`}>
                      {difficulty}
                    </span>
                    {meter !== undefined && (
                      <span className="px-1.5 py-0.5 rounded bg-white/[0.08] sc-mono tabular-nums text-[#F8FAFC] leading-none">
                        Lv {meter}
                      </span>
                    )}
                  </span>
                )}
                <span className="text-xs sc-mono tabular-nums text-[#94A3B8]">
                  {clampedAcc.toFixed(1)}% · Max {resultsSummary.maxCombo}
                </span>
              </div>
            </div>
            {gradeRing(52, "text-xl")}
          </div>

          <div className="pt-3 border-t border-white/[0.08] space-y-3">
            {judgmentBlock}
            {breakdown.timingTotal > 0 && (
              <div className="pt-2 border-t border-white/[0.06] space-y-1.5">
                <div className="flex items-center justify-between text-xs gap-2">
                  <span className="text-[#94A3B8]">Timing</span>
                  <span
                    className={`sc-mono tabular-nums font-medium ${TIMING_TONE_CLS[timing.tone]}`}
                  >
                    {timing.label}
                  </span>
                </div>
                {timingBreakdownBlock}
              </div>
            )}
          </div>

          <div className="pt-3 border-t border-white/[0.08] space-y-2.5">
            {showDiffSelector && activePick && (
              <DifficultyStrip
                charts={charts}
                selected={activePick}
                onSelect={setPickedDiff}
              />
            )}
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={handleLaunch}
                className="btn-accent flex-1 h-9 rounded-xl text-xs font-semibold text-white inline-flex items-center justify-center gap-2 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
              >
                <span>{isSameAsPlayed ? "Play again" : "Play"}</span>
                <kbd className="px-1.5 py-0.5 rounded bg-black/28 text-xs sc-mono leading-none">
                  Space
                </kbd>
              </button>
              {showNextTrack && onSelectNextTrack && (
                <button
                  type="button"
                  onClick={onSelectNextTrack}
                  aria-label={`Next song: ${nextTrackTitle}`}
                  className="h-9 px-3 rounded-xl bg-[#131927] border border-white/[0.14] text-xs font-medium text-[#CBD5E1] hover:text-white inline-flex items-center gap-1 cursor-pointer transition whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                >
                  <span>Next song</span>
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
                    <polyline points="9 18 15 12 9 6" />
                  </svg>
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    );
  }

  // 2. DESKTOP WIDE 2-COLUMN LANDSCAPE RESULTS (Full-Screen or Desktop Studio Right Stage)
  if (!isMobile) {
    return (
      <div
        role={fullStage ? "dialog" : "region"}
        aria-modal={fullStage ? true : undefined}
        aria-label="Chart completion results"
        className="absolute inset-0 z-20 bg-[#06080C] flex flex-col overflow-hidden"
      >
        <header className="shrink-0 flex items-center justify-between px-5 pt-3 pb-1">
          {onExit ? (
            <button
              type="button"
              onClick={onExit}
              aria-label={exitLabel}
              title="Back (Esc)"
              className="h-8 px-2 -ml-2 rounded-lg inline-flex items-center gap-1.5 text-xs font-medium text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.06] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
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
                <polyline points="15 18 9 12 15 6" />
              </svg>
              <span>Back</span>
              <kbd className="px-1.5 py-0.5 rounded bg-white/[0.06] text-xs sc-mono text-[#94A3B8] leading-none">
                Esc
              </kbd>
            </button>
          ) : (
            <span />
          )}

          <div className="flex items-center gap-1">
            {(!hideExport || fullStage) && (
              <button
                type="button"
                disabled={downloading}
                onClick={onDownloadZip}
                title={exportTitle}
                className="h-8 px-2.5 rounded-lg inline-flex items-center gap-1.5 text-xs font-medium text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] cursor-pointer disabled:opacity-50 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                {exportIcon}
                <span>{downloading ? "Exporting…" : "Export"}</span>
              </button>
            )}
            {!fullStage && onEnterFullScreen && (
              <button
                type="button"
                onClick={onEnterFullScreen}
                aria-label="Full screen results"
                title="Full screen"
                className="w-8 h-8 -mr-2 rounded-lg inline-flex items-center justify-center text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.1"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <polyline points="15 3 21 3 21 9" />
                  <polyline points="9 21 3 21 3 15" />
                  <line x1="21" y1="3" x2="14" y2="10" />
                  <line x1="3" y1="21" x2="10" y2="14" />
                </svg>
              </button>
            )}
            {fullStage && onExitFullHeight && (
              <button
                type="button"
                onClick={onExitFullHeight}
                aria-label="Exit full height"
                title="Exit full height"
                className="w-8 h-8 -mr-2 rounded-lg inline-flex items-center justify-center text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.06] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <svg
                  width="14"
                  height="14"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="2.1"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <polyline points="4 14 10 14 10 20" />
                  <polyline points="20 10 14 10 14 4" />
                  <line x1="14" y1="10" x2="21" y2="3" />
                  <line x1="3" y1="21" x2="10" y2="14" />
                </svg>
              </button>
            )}
          </div>
        </header>

        <div className="flex-1 min-h-0 overflow-y-auto px-6 pb-6 pt-2 flex items-center justify-center">
          <div className="w-full max-w-[740px] grid grid-cols-1 md:grid-cols-2 gap-8 items-center">
            {/* Left column: Hero + Accuracy/Max Combo + 1-click DifficultyStrip + Play again */}
            <div className="space-y-5">
              <div className="flex items-start justify-between gap-4">
                <div className="min-w-0 space-y-1.5">
                  {clearBadge && (
                    <span
                      className={`inline-block px-2 py-0.5 rounded-md text-xs font-semibold leading-tight ${clearBadge.cls}`}
                    >
                      {clearBadge.label}
                    </span>
                  )}
                  <h3 className="text-xl font-bold text-[#F8FAFC] leading-snug [text-wrap:balance] line-clamp-2">
                    {title}
                  </h3>
                  {difficulty && (
                    <div className="inline-flex items-center gap-1.5 text-xs">
                      <span
                        className={`w-1.5 h-1.5 rounded-full shrink-0 ${DIFF_DOT_COLORS[difficulty]}`}
                        aria-hidden="true"
                      />
                      <span className={`font-semibold ${DIFF_TONAL_TEXT[difficulty]}`}>
                        {difficulty}
                      </span>
                      {meter !== undefined && (
                        <span className="px-1.5 py-0.5 rounded bg-white/[0.08] sc-mono tabular-nums text-[#F8FAFC] leading-none">
                          Lv {meter}
                        </span>
                      )}
                    </div>
                  )}
                </div>
                {gradeRing(64, "text-2xl")}
              </div>

              <div className="grid grid-cols-2 pt-1">
                <div className="pr-4">
                  <div className="text-2xl font-extrabold sc-mono tabular-nums text-[#F8FAFC]">
                    {clampedAcc.toFixed(1)}%
                  </div>
                  <div className="text-xs text-[#94A3B8]">Accuracy</div>
                </div>
                <div className="pl-4 border-l border-white/[0.08]">
                  <div className="text-2xl font-extrabold sc-mono tabular-nums text-[#F8FAFC] whitespace-nowrap">
                    {resultsSummary.maxCombo}
                    {breakdown.totalNotes > 0 && (
                      <span className="text-xs font-normal text-[#94A3B8]">
                        {" "}
                        / {breakdown.totalNotes}
                      </span>
                    )}
                  </div>
                  <div className="text-xs text-[#94A3B8]">Max Combo</div>
                </div>
              </div>

              <div className="space-y-3 pt-3 border-t border-white/[0.08]">
                {showDiffSelector && activePick && (
                  <DifficultyStrip
                    charts={charts}
                    selected={activePick}
                    onSelect={setPickedDiff}
                  />
                )}

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={handleLaunch}
                    className="btn-accent flex-1 h-10 rounded-xl text-sm font-semibold text-white inline-flex items-center justify-center gap-2 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
                  >
                    <span>{isSameAsPlayed ? "Play again" : "Play"}</span>
                    <kbd className="px-1.5 py-0.5 rounded bg-black/28 text-xs sc-mono leading-none">
                      Space
                    </kbd>
                  </button>
                  {showNextTrack && onSelectNextTrack && (
                    <button
                      type="button"
                      onClick={onSelectNextTrack}
                      aria-label={`Next song: ${nextTrackTitle}`}
                      className="h-10 px-3.5 rounded-xl bg-[#131927] border border-white/[0.14] text-xs font-medium text-[#CBD5E1] hover:text-white inline-flex items-center gap-1 cursor-pointer transition whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
                    >
                      <span>Next song</span>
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
                        <polyline points="9 18 15 12 9 6" />
                      </svg>
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* Right column: Monotonic Judgments + Plain-English Timing details */}
            <div className="space-y-4 md:pl-8 md:border-l border-white/[0.08]">
              {judgmentBlock}

              <div className="pt-4 border-t border-white/[0.08] space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-[#94A3B8]">
                    Timing details
                  </span>
                  <span
                    className={`sc-mono tabular-nums font-semibold ${TIMING_TONE_CLS[timing.tone]}`}
                  >
                    {timing.label}
                  </span>
                </div>
                <p className="text-sm leading-relaxed text-[#CBD5E1]">
                  {timing.description}
                </p>
                {timingBreakdownBlock}
              </div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  // 3. MOBILE SINGLE-COLUMN FRAMELESS RESULTS (shared 1:1 with Mobile App)
  return (
    <div
      role={fullStage ? "dialog" : "region"}
      aria-modal={fullStage ? true : undefined}
      aria-label="Chart completion results"
      className="absolute inset-0 z-20 bg-[#06080C] flex flex-col overflow-hidden"
    >
      <header className="shrink-0 flex items-center justify-between gap-2 pt-[max(0.75rem,env(safe-area-inset-top))] pl-[max(1rem,env(safe-area-inset-left))] pr-[max(1rem,env(safe-area-inset-right))] pb-1">
        {onExit ? (
          <button
            type="button"
            onClick={onExit}
            aria-label={exitLabel}
            className="min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] active:bg-white/[0.08] inline-flex items-center justify-center gap-1.5 text-sm font-medium cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
          >
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <polyline points="15 18 9 12 15 6" />
            </svg>
            <span>Back</span>
          </button>
        ) : (
          <span />
        )}

        <button
          type="button"
          disabled={downloading}
          onClick={onDownloadZip}
          title={exportTitle}
          className="min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] active:bg-white/[0.08] text-xs font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          {exportIcon}
          <span>{downloading ? "Exporting…" : "Export"}</span>
        </button>
      </header>

      <div className="flex-1 min-h-0 overflow-y-auto pl-[max(1.25rem,env(safe-area-inset-left))] pr-[max(1.25rem,env(safe-area-inset-right))] pb-[max(2.5rem,env(safe-area-inset-bottom))] pt-2 flex flex-col">
        <div className="my-auto w-full max-w-[400px] mx-auto space-y-5">
          {/* Hero: Wrapped Title + separated Difficulty/Lv N + Grade Dial */}
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0 space-y-1.5">
              {clearBadge && (
                <span
                  className={`inline-block px-2 py-0.5 rounded-md text-xs font-semibold leading-tight ${clearBadge.cls}`}
                >
                  {clearBadge.label}
                </span>
              )}
              <h3 className="text-lg font-bold text-[#F8FAFC] leading-snug [text-wrap:balance] line-clamp-2">
                {title}
              </h3>
              {difficulty && (
                <div className="inline-flex items-center gap-1.5 text-xs">
                  <span
                    className={`w-1.5 h-1.5 rounded-full shrink-0 ${DIFF_DOT_COLORS[difficulty]}`}
                    aria-hidden="true"
                  />
                  <span className={`font-semibold ${DIFF_TONAL_TEXT[difficulty]}`}>
                    {difficulty}
                  </span>
                  {meter !== undefined && (
                    <span className="px-1.5 py-0.5 rounded bg-white/[0.08] sc-mono tabular-nums text-[#F8FAFC] leading-none">
                      Lv {meter}
                    </span>
                  )}
                </div>
              )}
            </div>
            {gradeRing(64, "text-2xl")}
          </div>

          {/* Clean 2-col Hero: Accuracy + Max Combo (never raw -15 ms in hero) */}
          <div className="grid grid-cols-2 py-3 border-y border-white/[0.08]">
            <div className="pr-4">
              <div className="text-xs font-medium text-[#94A3B8]">Accuracy</div>
              <div className="mt-0.5 text-2xl font-extrabold sc-mono tabular-nums text-[#F8FAFC]">
                {clampedAcc.toFixed(1)}%
              </div>
            </div>
            <div className="pl-4 border-l border-white/[0.08]">
              <div className="text-xs font-medium text-[#94A3B8]">Max Combo</div>
              <div className="mt-0.5 text-2xl font-extrabold sc-mono tabular-nums text-[#F8FAFC] whitespace-nowrap">
                {resultsSummary.maxCombo}
                {breakdown.totalNotes > 0 && (
                  <span className="text-xs font-normal text-[#94A3B8]">
                    {" "}
                    / {breakdown.totalNotes}
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Monotonic Judgments + Expandable plain-English Timing details */}
          <div className="space-y-3">
            {judgmentBlock}

            <div className="pt-2 border-t border-white/[0.06]">
              <button
                type="button"
                aria-expanded={timingOpen}
                onClick={() => setTimingOpen((v) => !v)}
                className="w-[calc(100%+0.75rem)] -mx-1.5 px-1.5 min-h-[44px] rounded-lg py-2 flex items-center justify-between text-xs text-[#94A3B8] hover:text-[#CBD5E1] cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <span>Timing details</span>
                <span
                  className={`inline-flex items-center gap-1.5 font-medium ${TIMING_TONE_CLS[timing.tone]}`}
                >
                  <span className="sc-mono tabular-nums">{timing.label}</span>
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
                    className={`transition-transform ${timingOpen ? "rotate-180" : ""}`}
                  >
                    <polyline points="6 9 12 15 18 9" />
                  </svg>
                </span>
              </button>

              {timingOpen && (
                <div className="pt-1.5 pb-1 space-y-2">
                  <p className="text-sm leading-relaxed text-[#CBD5E1]">
                    {timing.description}
                  </p>
                  {timingBreakdownBlock}
                </div>
              )}
            </div>
          </div>

          {/* Silent DifficultyStepper + Primary Play again / Play CTA + Next song */}
          <div className="pt-3 border-t border-white/[0.08] space-y-3">
            {showDiffSelector && activePick && (
              <DifficultyStepper
                charts={charts}
                selected={activePick}
                onSelect={setPickedDiff}
              />
            )}

            <button
              type="button"
              onClick={handleLaunch}
              className="btn-accent w-full h-12 rounded-xl text-sm font-semibold text-white cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70 focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
            >
              {isSameAsPlayed ? "Play again" : "Play"}
            </button>

            {showNextTrack && onSelectNextTrack && (
              <button
                type="button"
                onClick={onSelectNextTrack}
                aria-label={`Next song: ${nextTrackTitle}`}
                className="w-full min-h-[44px] px-4 rounded-xl bg-[#0B0F18] border border-white/[0.1] text-xs font-medium text-[#E2E8F0] hover:text-[#F8FAFC] active:bg-white/[0.08] inline-flex items-center justify-center gap-1 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <span>Next song</span>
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
                  <polyline points="9 18 15 12 9 6" />
                </svg>
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
