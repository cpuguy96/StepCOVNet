import { useEffect, useId, useRef, useState } from "react";
import { useDialogFocus } from "../components/ChunkErrorBoundary";
import { DifficultyStepper } from "@chart/DifficultyStepper";
import {
  computeTimingBreakdown,
  DIFF_TONAL_TEXT,
  formatMissDetail,
  formatPlainTimingSummary,
  formatSignedOffsetMs,
  type DifficultyChoice,
} from "@chart/chartConstants";
import { JUDGMENT_META, type GameSummary, type LetterGrade } from "@chart/GameEngine";
import type { DifficultyName } from "@chart/SmParser";
import { BackIcon, PlayIcon, RestartIcon, ShareIcon } from "../components/Icons";

export interface PlayResultsViewProps {
  songTitle: string;
  difficulty: DifficultyName;
  meter: number;
  summary: GameSummary;
  audioOffsetMs: number;
  autoplay: boolean;
  isNewBest: boolean;
  exporting?: boolean;
  /** Initial expanded state of the Timing details accordion (defaults to false). */
  initialTimingOpen?: boolean;
  availableDifficulties?: ReadonlyArray<DifficultyChoice>;
  onPlayAgain: () => void;
  onSelectDifficulty?: (difficulty: DifficultyName) => void;
  onPlayManually?: (difficulty: DifficultyName) => void;
  onOpenSongSetup?: () => void;
  onExportSm: () => void;
  onExitLibrary: () => void;
}

const GRADE_THEME: Record<LetterGrade, { stroke: string; text: string }> = {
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
 * Unified frameless Mobile App Results screen matching Mobile Web Results 1:1:
 * - Safe top bar (`< Back`, monochrome tray `Export`)
 * - Wrapped song title + separated tonal Difficulty & mono `Lv N` + circular Grade dial
 * - Monotonic tokens.css judgment bar & flat 2-col counts (neutral #F8FAFC counts,
 *   neutral outline ring Holds — no rainbow numbers or nested card walls)
 * - Expandable plain-English Timing details ("15 ms early" / "On beat" / "15 ms late")
 * - Silent DifficultyStepper above 48px #2563EB Play again -> Play + quiet Library link.
 */
export function PlayResultsView({
  songTitle,
  difficulty,
  meter,
  summary,
  audioOffsetMs,
  autoplay,
  isNewBest,
  exporting = false,
  initialTimingOpen = false,
  availableDifficulties,
  onPlayAgain,
  onSelectDifficulty,
  onPlayManually,
  onExportSm,
  onExitLibrary,
}: PlayResultsViewProps) {
  const [pickedDiff, setPickedDiff] = useState<DifficultyName>(difficulty);
  const [timingOpen, setTimingOpen] = useState(initialTimingOpen);
  const timingPanelId = useId();
  const dialogRef = useRef<HTMLDivElement | null>(null);
  useDialogFocus(true, dialogRef);

  useEffect(() => {
    setPickedDiff(difficulty);
  }, [difficulty]);

  const theme = GRADE_THEME[summary.grade];
  const rawAcc = Number.isFinite(summary.accuracyPct) ? summary.accuracyPct : 0;
  const clampedAcc = Math.max(0, Math.min(100, rawAcc));
  const ringRadius = 29;
  const ringCircumference = 2 * Math.PI * ringRadius;
  const ringDashOffset = ringCircumference * (1 - clampedAcc / 100);

  const breakdown = computeTimingBreakdown(summary);
  const rawTotalJudged = breakdown.judgedTotal;
  const totalJudged = Math.max(1, rawTotalJudged);
  const segments = [
    { key: "marvelous" as const, label: "Marvelous", count: breakdown.counts.marvelous, color: JUDGMENT_META.marvelous.color },
    { key: "perfect" as const, label: "Perfect", count: breakdown.counts.perfect, color: JUDGMENT_META.perfect.color },
    { key: "great" as const, label: "Great", count: breakdown.counts.great, color: JUDGMENT_META.great.color },
    { key: "good" as const, label: "Good", count: breakdown.counts.good, color: JUDGMENT_META.good.color },
    { key: "miss" as const, label: "Miss", count: breakdown.counts.miss, color: JUDGMENT_META.miss.color },
  ];

  const totalHolds = summary.holdOkCount + summary.holdNgCount;
  const missDetail = formatMissDetail(
    breakdown.missedNotes,
    breakdown.extraTaps,
  );
  const timingSummary = formatPlainTimingSummary(summary.meanOffsetMs);

  const canSwitchDiff = Boolean(
    availableDifficulties &&
      availableDifficulties.length > 1 &&
      onSelectDifficulty,
  );
  const diffChanged = pickedDiff !== difficulty;

  const handlePrimaryAction = () => {
    if (autoplay) {
      if (onPlayManually) {
        onPlayManually(pickedDiff);
      } else if (diffChanged && onSelectDifficulty) {
        onSelectDifficulty(pickedDiff);
      } else {
        onPlayAgain();
      }
      return;
    }
    if (diffChanged && onSelectDifficulty) {
      onSelectDifficulty(pickedDiff);
    } else {
      onPlayAgain();
    }
  };

  const handleReplayAutoplay = () => {
    if (diffChanged && onSelectDifficulty) {
      onSelectDifficulty(pickedDiff);
    } else {
      onPlayAgain();
    }
  };

  return (
    <div
      ref={dialogRef}
      tabIndex={-1}
      role="dialog"
      aria-modal="true"
      aria-label={autoplay ? "Autoplay complete" : "Play results"}
      className="absolute inset-0 z-30 bg-[#06080C] flex flex-col overflow-hidden focus:outline-none"
    >
      {/* Safe top bar */}
      <header className="px-4 pt-safe-top pb-2 [@media(max-height:500px)]:pt-[calc(var(--sc-safe-top)+0.25rem)] [@media(max-height:500px)]:pb-1.5 bg-[#06080C]/90 backdrop-blur-md border-b border-white/[0.06] shrink-0 flex items-center justify-between gap-3">
        <button
          type="button"
          onClick={onExitLibrary}
          aria-label="Back to library"
          className="min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] text-[13px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          <BackIcon />
          <span>Back</span>
        </button>

        <button
          type="button"
          disabled={exporting}
          aria-busy={exporting || undefined}
          onClick={onExportSm}
          aria-label={
            exporting
              ? `Exporting ${songTitle}`
              : `Export ${songTitle} as StepMania ZIP`
          }
          className="min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] text-[13px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed active:scale-95 transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
        >
          <ShareIcon />
          <span>{exporting ? "Exporting…" : "Export"}</span>
        </button>
      </header>

      {/* Frameless vertical stack */}
      <div className="flex-1 min-h-0 sc-scroll px-4 pt-1 pb-[calc(var(--sc-safe-bottom)+1rem)] [@media(max-height:500px)]:pb-[calc(var(--sc-safe-bottom)+0.25rem)] flex flex-col">
        {autoplay ? (
          /* Honest Autoplay completion view (never shows a fake S / 100% player win screen) */
          <div className="my-auto w-full max-w-md mx-auto py-2 space-y-6 [@media(max-height:500px)]:py-1.5 [@media(max-height:500px)]:space-y-3">
            <section className="space-y-2 text-center">
              <div className="inline-flex items-center px-2.5 py-1 rounded-lg bg-[#38BDF8]/15 border border-[#38BDF8]/35 text-[12px] font-semibold text-[#7DD3FC]">
                Autoplay
              </div>
              <h1 className="text-[22px] font-semibold text-[#F8FAFC] leading-snug break-words">
                {songTitle}
              </h1>
              <div className="flex flex-wrap items-center justify-center gap-1.5">
                <span
                  className={`text-[13px] font-semibold ${DIFF_TONAL_TEXT[difficulty]}`}
                >
                  {difficulty}
                </span>
                <span className="px-2 py-0.5 rounded-md bg-[#131927] border border-white/[0.08] text-[12px] font-semibold sc-mono tabular-nums text-[#F8FAFC]">
                  Lv {meter}
                </span>
              </div>
              <p className="text-[14px] text-[#94A3B8] pt-1">
                Autoplay complete
                {breakdown.totalNotes > 0 ? ` · ${breakdown.totalNotes} notes` : ""}
              </p>
            </section>

            <div className="space-y-3">
              {canSwitchDiff && availableDifficulties && (
                <DifficultyStepper
                  charts={availableDifficulties}
                  selected={pickedDiff}
                  onSelect={setPickedDiff}
                />
              )}

              <button
                type="button"
                onClick={handlePrimaryAction}
                className="btn-accent w-full h-12 rounded-2xl text-[15px] font-semibold text-white inline-flex items-center justify-center gap-2 cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/80 focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
              >
                <PlayIcon />
                <span>Play</span>
              </button>

              <button
                type="button"
                onClick={handleReplayAutoplay}
                className="w-full min-h-[44px] rounded-xl bg-[#131927] border border-white/[0.12] hover:border-white/[0.24] text-[14px] font-semibold text-[#F8FAFC] inline-flex items-center justify-center gap-1.5 cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <RestartIcon />
                <span>Replay Autoplay</span>
              </button>

              <button
                type="button"
                onClick={onExitLibrary}
                className="w-full min-h-[44px] rounded-xl bg-[#0B0F18] border border-white/[0.1] hover:border-white/[0.2] text-[14px] font-medium text-[#E2E8F0] hover:text-[#F8FAFC] active:bg-white/[0.08] inline-flex items-center justify-center gap-1.5 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <BackIcon />
                <span>Back to library</span>
              </button>
            </div>
          </div>
        ) : (
        <div className="my-auto w-full max-w-md mx-auto py-2 space-y-5 [@media(max-height:500px)]:py-1.5 [@media(max-height:500px)]:space-y-3">
          {/* Song Title + separated Difficulty / Lv N + Grade Ring */}
          <section className="flex items-center justify-between gap-4">
            <div className="min-w-0 flex-1 space-y-1.5">
              <h1 className="text-[20px] font-semibold text-[#F8FAFC] leading-snug break-words">
                {songTitle}
              </h1>
              <div className="flex flex-wrap items-center gap-1.5">
                <span
                  className={`text-[13px] font-semibold ${DIFF_TONAL_TEXT[difficulty]}`}
                >
                  {difficulty}
                </span>
                <span className="px-2 py-0.5 rounded-md bg-[#131927] border border-white/[0.08] text-[12px] font-semibold sc-mono tabular-nums text-[#F8FAFC]">
                  Lv {meter}
                </span>
                {!autoplay && summary.fullCombo && (
                  <span className="px-2 py-0.5 rounded-md bg-[#10B981]/15 text-[#34D399] text-[12px] font-semibold">
                    Full Combo
                  </span>
                )}
                {!autoplay && isNewBest && (
                  <span className="px-2 py-0.5 rounded-md bg-[#F59E0B]/15 text-[#FBBF24] text-[12px] font-semibold">
                    New Best
                  </span>
                )}
              </div>
            </div>

            <div
              role="img"
              aria-label={`Grade ${summary.grade}, ${clampedAcc.toFixed(1)} percent accuracy`}
              className="relative w-[68px] h-[68px] shrink-0 flex items-center justify-center"
            >
              <svg
                width="68"
                height="68"
                viewBox="0 0 68 68"
                aria-hidden="true"
                className="-rotate-90"
              >
                <circle
                  cx="34"
                  cy="34"
                  r={ringRadius}
                  fill="none"
                  stroke="rgba(255,255,255,0.08)"
                  strokeWidth="5"
                />
                <circle
                  cx="34"
                  cy="34"
                  r={ringRadius}
                  fill="none"
                  stroke={theme.stroke}
                  strokeWidth="5"
                  strokeLinecap="round"
                  strokeDasharray={ringCircumference}
                  strokeDashoffset={ringDashOffset}
                />
              </svg>
              <span
                aria-hidden="true"
                className={`absolute text-[26px] font-black leading-none ${theme.text}`}
              >
                {summary.grade}
              </span>
            </div>
          </section>

          {/* 2-col Hero Metrics */}
          <section className="grid grid-cols-2 py-3 border-y border-white/[0.08]">
            <div className="pr-3 min-w-0">
              <div className="text-[12px] font-medium text-[#94A3B8]">
                Accuracy
              </div>
              <div className="mt-0.5 text-[24px] min-[360px]:text-[28px] font-bold text-[#F8FAFC] sc-mono tabular-nums leading-none">
                {clampedAcc.toFixed(1)}%
              </div>
            </div>
            <div className="pl-3 min-w-0 border-l border-white/[0.08]">
              <div className="text-[12px] font-medium text-[#94A3B8]">
                Max Combo
              </div>
              <div className="mt-0.5 text-[24px] min-[360px]:text-[28px] font-bold text-[#F8FAFC] sc-mono tabular-nums leading-none whitespace-nowrap">
                {summary.maxCombo}
                {breakdown.totalNotes > 0 && (
                  <span className="text-[12px] min-[360px]:text-[13px] font-medium text-[#94A3B8] ml-1">
                    / {breakdown.totalNotes}
                  </span>
                )}
              </div>
            </div>
          </section>

          {/* Monotonic judgment bar + flat 2-col breakdown */}
          <section aria-label="Judgment breakdown" className="space-y-3">
            {rawTotalJudged > 0 && (
              <div
                aria-hidden="true"
                className="h-2 rounded-full bg-white/[0.06] overflow-hidden flex gap-[1px]"
              >
                {segments.map((seg) => {
                  if (seg.count <= 0) return null;
                  return (
                    <div
                      key={seg.key}
                      style={{
                        width: `${(seg.count / totalJudged) * 100}%`,
                        backgroundColor: seg.color,
                      }}
                    />
                  );
                })}
              </div>
            )}

            <div className="grid grid-cols-2 gap-x-3 min-[360px]:gap-x-5 gap-y-2">
              {segments.map((seg) => (
                <div
                  key={seg.key}
                  title={seg.key === "miss" ? missDetail : undefined}
                  className="flex items-center justify-between gap-1.5 min-[360px]:gap-2 text-[13px] min-[360px]:text-[14px] min-w-0"
                >
                  <span className="inline-flex items-center gap-1.5 min-[360px]:gap-2 text-[#CBD5E1] min-w-0 truncate">
                    <span
                      className="w-2 h-2 rounded-full shrink-0"
                      style={{ backgroundColor: seg.color }}
                      aria-hidden="true"
                    />
                    <span className="truncate">{seg.label}</span>
                  </span>
                  <span className="font-semibold sc-mono tabular-nums text-[#F8FAFC] shrink-0">
                    {seg.count}
                    {seg.key === "miss" && missDetail && (
                      <span className="sr-only"> ({missDetail})</span>
                    )}
                  </span>
                </div>
              ))}

              <div className="col-span-2 pt-2 mt-0.5 border-t border-white/[0.06] flex items-center justify-between gap-2 text-[13px] min-[360px]:text-[14px] min-w-0">
                <span className="inline-flex items-center gap-1.5 min-[360px]:gap-2 text-[#CBD5E1] min-w-0 truncate">
                  <span
                    className="w-2 h-2 rounded-full shrink-0 border border-[#94A3B8]"
                    aria-hidden="true"
                  />
                  <span className="truncate">
                    {totalHolds > 0 ? "Holds" : "Notes Hit"}
                  </span>
                </span>
                {totalHolds > 0 ? (
                  <span className="font-semibold sc-mono tabular-nums text-[#F8FAFC] whitespace-nowrap shrink-0">
                    {summary.holdOkCount} OK
                    {summary.holdNgCount > 0 && (
                      <span className="text-[#FF8FA3] ml-1">
                        {summary.holdNgCount} NG
                      </span>
                    )}
                  </span>
                ) : (
                  <span className="font-semibold sc-mono tabular-nums text-[#F8FAFC] whitespace-nowrap shrink-0">
                    {breakdown.notesHit}
                    <span className="text-[#94A3B8] font-normal">
                      {" "}
                      / {breakdown.totalNotes}
                    </span>
                  </span>
                )}
              </div>
            </div>
          </section>

          {/* Expandable plain-English Timing details */}
          {!autoplay && (
            <section
              aria-label="Timing details"
              className="border-t border-white/[0.08] pt-3"
            >
              <button
                type="button"
                aria-expanded={timingOpen}
                aria-controls={timingOpen ? timingPanelId : undefined}
                onClick={() => setTimingOpen((v) => !v)}
                className="w-full min-h-[44px] rounded-lg flex items-center justify-between gap-3 text-left cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
              >
                <span className="text-[14px] font-medium text-[#CBD5E1]">
                  Timing details
                </span>
                <span className="inline-flex items-center gap-2">
                  <span
                    className={`text-[13px] font-semibold sc-mono tabular-nums ${TIMING_TONE_CLS[timingSummary.tone]}`}
                  >
                    {timingSummary.label}
                  </span>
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
                    className={`text-[#94A3B8] transition-transform ${
                      timingOpen ? "rotate-180" : ""
                    }`}
                  >
                    <polyline points="6 9 12 15 18 9" />
                  </svg>
                </span>
              </button>

              {timingOpen && (
                <div id={timingPanelId} className="pt-2 pb-1 space-y-2.5">
                  <p className="text-[14px] text-[#CBD5E1]">
                    {timingSummary.description}
                  </p>
                  {breakdown.timingTotal > 0 && (
                    <>
                      <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-1 text-[12px] sc-mono tabular-nums">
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
                        className="h-1.5 rounded-full bg-white/[0.08] overflow-hidden flex"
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
                  )}
                  <div className="flex items-center justify-between text-[12px] sc-mono tabular-nums text-[#94A3B8]">
                    <span>Audio Sync</span>
                    <span>{formatSignedOffsetMs(audioOffsetMs)}</span>
                  </div>
                </div>
              )}
            </section>
          )}

          {/* Silent DifficultyStepper directly above Play again -> Play + quiet Library */}
          <div className="pt-1 space-y-3">
            {canSwitchDiff && availableDifficulties && (
              <DifficultyStepper
                charts={availableDifficulties}
                selected={pickedDiff}
                onSelect={setPickedDiff}
              />
            )}

            <button
              type="button"
              onClick={handlePrimaryAction}
              className="btn-accent w-full h-12 rounded-2xl text-[15px] font-semibold text-white inline-flex items-center justify-center gap-2 cursor-pointer active:scale-[0.99] transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/80 focus-visible:ring-offset-1 focus-visible:ring-offset-[#06080C]"
            >
              {diffChanged ? <PlayIcon /> : <RestartIcon />}
              <span>{diffChanged ? "Play" : "Play again"}</span>
            </button>

            <button
              type="button"
              onClick={onExitLibrary}
              className="w-full min-h-[44px] rounded-xl bg-[#0B0F18] border border-white/[0.1] hover:border-white/[0.2] text-[14px] font-medium text-[#E2E8F0] hover:text-[#F8FAFC] active:bg-white/[0.08] inline-flex items-center justify-center gap-1.5 cursor-pointer transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/70"
            >
              <BackIcon />
              <span>Back to library</span>
            </button>
          </div>
        </div>
        )}
      </div>
    </div>
  );
}
