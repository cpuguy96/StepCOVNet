import { useEffect, useState } from "react";
import { DifficultyStepper } from "@chart/DifficultyStepper";
import {
  DIFF_TONAL_TEXT,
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
  availableDifficulties?: ReadonlyArray<DifficultyChoice>;
  onPlayAgain: () => void;
  onSelectDifficulty?: (difficulty: DifficultyName) => void;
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
  availableDifficulties,
  onPlayAgain,
  onSelectDifficulty,
  onExportSm,
  onExitLibrary,
}: PlayResultsViewProps) {
  const [pickedDiff, setPickedDiff] = useState<DifficultyName>(difficulty);
  const [timingOpen, setTimingOpen] = useState(false);

  useEffect(() => {
    setPickedDiff(difficulty);
  }, [difficulty]);

  const { counts } = summary;
  const theme = GRADE_THEME[summary.grade];
  const rawAcc = Number.isFinite(summary.accuracyPct) ? summary.accuracyPct : 0;
  const clampedAcc = Math.max(0, Math.min(100, rawAcc));
  const ringRadius = 29;
  const ringCircumference = 2 * Math.PI * ringRadius;
  const ringDashOffset = ringCircumference * (1 - clampedAcc / 100);

  const totalJudged = Math.max(
    1,
    counts.marvelous + counts.perfect + counts.great + counts.good + counts.miss,
  );
  const segments = [
    { key: "marvelous" as const, label: "Marvelous", count: counts.marvelous, color: JUDGMENT_META.marvelous.color },
    { key: "perfect" as const, label: "Perfect", count: counts.perfect, color: JUDGMENT_META.perfect.color },
    { key: "great" as const, label: "Great", count: counts.great, color: JUDGMENT_META.great.color },
    { key: "good" as const, label: "Good", count: counts.good, color: JUDGMENT_META.good.color },
    { key: "miss" as const, label: "Miss", count: counts.miss, color: JUDGMENT_META.miss.color },
  ];

  const totalHolds = summary.holdOkCount + summary.holdNgCount;
  const hitNotes =
    counts.marvelous + counts.perfect + counts.great + counts.good;
  const totalNotesCount =
    summary.totalNotes > 0 ? summary.totalNotes : totalJudged;

  const timingSummary = formatPlainTimingSummary(summary.meanOffsetMs);
  const totalOffCenter = summary.earlyCount + summary.lateCount;
  const earlyPct =
    totalOffCenter > 0
      ? Math.round((summary.earlyCount / totalOffCenter) * 100)
      : 50;

  const canSwitchDiff = Boolean(
    availableDifficulties &&
      availableDifficulties.length > 1 &&
      onSelectDifficulty,
  );
  const diffChanged = pickedDiff !== difficulty;

  const handlePrimaryAction = () => {
    if (diffChanged && onSelectDifficulty) {
      onSelectDifficulty(pickedDiff);
    } else {
      onPlayAgain();
    }
  };

  return (
    <div
      role="dialog"
      aria-label="Play results"
      className="absolute inset-0 z-30 bg-[#06080C] flex flex-col overflow-hidden"
    >
      {/* Safe top bar */}
      <header className="px-4 pt-safe-top pb-2 shrink-0 flex items-center justify-between gap-3">
        <button
          type="button"
          onClick={onExitLibrary}
          aria-label="Back to library"
          className="min-w-[44px] h-11 px-2 -ml-2 rounded-xl text-[14px] font-medium text-[#CBD5E1] hover:text-[#F8FAFC] inline-flex items-center gap-1 cursor-pointer active:scale-95 transition"
        >
          <BackIcon />
          <span>Back</span>
        </button>

        <button
          type="button"
          disabled={exporting}
          onClick={onExportSm}
          aria-label={
            exporting
              ? `Exporting ${songTitle}`
              : `Export ${songTitle} as StepMania ZIP`
          }
          className="min-w-[44px] h-11 px-3 rounded-xl border border-white/[0.1] bg-[#0B0F17]/80 text-[#E2E8F0] hover:text-[#F8FAFC] text-[13px] font-medium inline-flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50 active:scale-95 transition"
        >
          <ShareIcon />
          <span>{exporting ? "Saving..." : "Export"}</span>
        </button>
      </header>

      {/* Frameless vertical stack */}
      <div className="flex-1 min-h-0 sc-scroll px-4 pt-1 pb-safe-nav flex flex-col">
        <div className="my-auto w-full max-w-md mx-auto py-2 space-y-5">
          {/* Song Title + separated Difficulty / Lv N + Grade Ring */}
          <section className="flex items-center justify-between gap-4">
            <div className="min-w-0 flex-1 space-y-1.5">
              <h1 className="text-[20px] font-semibold text-[#F8FAFC] leading-snug break-words">
                {songTitle}
              </h1>
              <div className="flex flex-wrap items-center gap-1.5">
                <span
                  className={`text-[13px] font-semibold ${
                    autoplay ? "text-[#CBD5E1]" : DIFF_TONAL_TEXT[difficulty]
                  }`}
                >
                  {autoplay ? "Watch" : difficulty}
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

            <div className="relative w-[68px] h-[68px] shrink-0 flex items-center justify-center">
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
                className={`absolute text-[26px] font-black leading-none ${theme.text}`}
              >
                {summary.grade}
              </span>
            </div>
          </section>

          {/* 2-col Hero Metrics */}
          <section className="grid grid-cols-2 py-3 border-y border-white/[0.08]">
            <div className="pr-3">
              <div className="text-[12px] font-medium text-[#94A3B8]">
                Accuracy
              </div>
              <div className="mt-0.5 text-[28px] font-bold text-[#F8FAFC] sc-mono tabular-nums leading-none">
                {clampedAcc.toFixed(1)}%
              </div>
            </div>
            <div className="pl-3 border-l border-white/[0.08]">
              <div className="text-[12px] font-medium text-[#94A3B8]">
                Max Combo
              </div>
              <div className="mt-0.5 text-[28px] font-bold text-[#F8FAFC] sc-mono tabular-nums leading-none">
                {summary.maxCombo}
                {summary.totalNotes > 0 && (
                  <span className="text-[13px] font-medium text-[#94A3B8] ml-1">
                    / {summary.totalNotes}
                  </span>
                )}
              </div>
            </div>
          </section>

          {/* Monotonic judgment bar + flat 2-col breakdown */}
          <section aria-label="Judgment breakdown" className="space-y-3">
            <div className="h-2 rounded-full bg-white/[0.06] overflow-hidden flex">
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

            <div className="grid grid-cols-2 gap-x-5 gap-y-2">
              {segments.map((seg) => (
                <div
                  key={seg.key}
                  className="flex items-center justify-between gap-2 text-[14px]"
                >
                  <span className="inline-flex items-center gap-2 text-[#CBD5E1]">
                    <span
                      className="w-2 h-2 rounded-full shrink-0"
                      style={{ backgroundColor: seg.color }}
                      aria-hidden="true"
                    />
                    <span>{seg.label}</span>
                  </span>
                  <span className="font-semibold sc-mono tabular-nums text-[#F8FAFC]">
                    {seg.count}
                  </span>
                </div>
              ))}

              <div className="flex items-center justify-between gap-2 text-[14px]">
                <span className="inline-flex items-center gap-2 text-[#CBD5E1]">
                  <span
                    className="w-2 h-2 rounded-full shrink-0 border border-[#94A3B8]"
                    aria-hidden="true"
                  />
                  <span>{totalHolds > 0 ? "Holds" : "Notes Hit"}</span>
                </span>
                {totalHolds > 0 ? (
                  <span className="font-semibold sc-mono tabular-nums text-[#F8FAFC]">
                    {summary.holdOkCount} OK
                    {summary.holdNgCount > 0 && (
                      <span className="text-[#FF6B84] ml-1.5">
                        {summary.holdNgCount} NG
                      </span>
                    )}
                  </span>
                ) : (
                  <span className="font-semibold sc-mono tabular-nums text-[#F8FAFC]">
                    {hitNotes}/{totalNotesCount}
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
                onClick={() => setTimingOpen((v) => !v)}
                className="w-full min-h-[44px] flex items-center justify-between gap-3 text-left cursor-pointer"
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
                <div className="pt-2 pb-1 space-y-2.5">
                  <p className="text-[14px] text-[#CBD5E1]">
                    {timingSummary.description}
                  </p>
                  <div className="flex items-center justify-between text-[12px] sc-mono tabular-nums text-[#94A3B8]">
                    <span>Early {summary.earlyCount}</span>
                    <span>Audio Sync {formatSignedOffsetMs(audioOffsetMs)}</span>
                    <span>Late {summary.lateCount}</span>
                  </div>
                  {totalOffCenter > 0 && (
                    <div className="h-1.5 rounded-full bg-white/[0.08] overflow-hidden flex">
                      <div
                        className="h-full bg-[#38BDF8]"
                        style={{ width: `${earlyPct}%` }}
                      />
                      <div
                        className="h-full bg-[#F59E0B]"
                        style={{ width: `${100 - earlyPct}%` }}
                      />
                    </div>
                  )}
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
              className="btn-accent w-full h-12 rounded-2xl text-[15px] font-semibold text-white inline-flex items-center justify-center gap-2 cursor-pointer active:scale-[0.99] transition"
            >
              {diffChanged ? <PlayIcon /> : <RestartIcon />}
              <span>{diffChanged ? "Play" : "Play again"}</span>
            </button>

            <button
              type="button"
              onClick={onExitLibrary}
              className="w-full min-h-[44px] rounded-xl text-[14px] font-medium text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-white/[0.05] inline-flex items-center justify-center cursor-pointer transition"
            >
              Library
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
