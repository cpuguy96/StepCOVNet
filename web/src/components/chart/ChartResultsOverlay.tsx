import {
  DIFF_DOT_COLORS,
  DIFFICULTY_STYLES,
  formatSignedOffsetMs,
  pickSuggestedDifficulty,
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
  exitLabel?: string;
  availableDifficulties?: ReadonlyArray<DifficultyChoice>;
  nextDifficulty?: { difficulty: DifficultyName; meter: number } | null;
  nextTrackTitle?: string | null;
  onExit?: () => void;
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
  D: { stroke: "#FF3B5C", text: "text-[#FF5C77]" },
};

const DIFF_TEXT_COLORS: Record<DifficultyName, string> = {
  Beginner: "text-[#38BDF8]",
  Easy: "text-[#4ADE80]",
  Medium: "text-[#FBBF24]",
  Hard: "text-[#FF5C77]",
  Challenge: "text-[#C084FC]",
};

export function ChartResultsOverlay({
  title,
  difficulty,
  meter,
  resultsSummary,
  downloading,
  fullStage = false,
  exitLabel = "Exit Play Along",
  availableDifficulties,
  nextDifficulty,
  nextTrackTitle,
  onExit,
  onPlayAgain,
  onDownloadZip,
  onSelectNextDifficulty,
  onSelectNextTrack,
}: ChartResultsOverlayProps) {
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
    ? {
        label: "All Marvelous",
        cls: "bg-[#38BDF8]/15 text-[#7DD3FC]",
      }
    : allPerfect
      ? {
          label: "All Perfect",
          cls: "bg-[#FACC15]/15 text-[#FDE047]",
        }
      : resultsSummary.fullCombo
        ? {
            label: "Full Combo",
            cls: "bg-[#10B981]/15 text-[#34D399]",
          }
        : null;

  const ringRadius = 29;
  const ringCircumference = 2 * Math.PI * ringRadius;
  const rawAcc = Number.isFinite(resultsSummary.accuracyPct)
    ? resultsSummary.accuracyPct
    : 0;
  const clampedAcc = Math.min(100, Math.max(0, rawAcc));
  const ringOffset = ringCircumference * (1 - clampedAcc / 100);

  const tapTotal =
    counts.marvelous +
    counts.perfect +
    counts.great +
    counts.good +
    counts.miss;
  const hitsTotal = Math.max(0, tapTotal - counts.miss);
  const holdTotal = resultsSummary.holdOkCount + resultsSummary.holdNgCount;
  const earlyLateTotal = resultsSummary.earlyCount + resultsSummary.lateCount;
  const earlyPct =
    earlyLateTotal > 0
      ? (resultsSummary.earlyCount / earlyLateTotal) * 100
      : 50;

  const meanMs = resultsSummary.meanOffsetMs;
  const timingReadout =
    meanMs === null || !Number.isFinite(meanMs)
      ? { label: "Avg Timing", value: "--", cls: "text-[#94A3B8]" }
      : Math.abs(meanMs) < 1
        ? { label: "Avg Timing", value: "On beat", cls: "text-[#34D399]" }
        : {
            label: "Avg Timing",
            value: formatSignedOffsetMs(meanMs),
            cls:
              Math.abs(meanMs) <= 10
                ? "text-[#34D399]"
                : meanMs < 0
                  ? "text-[#7DD3FC]"
                  : "text-[#FBBF24]",
          };

  const judgmentRows = [
    {
      label: "Marvelous",
      count: counts.marvelous,
      dotColor: "bg-[#38BDF8]",
      numColor: "text-[#38BDF8]",
    },
    {
      label: "Perfect",
      count: counts.perfect,
      dotColor: "bg-[#FACC15]",
      numColor: "text-[#FACC15]",
    },
    {
      label: "Great",
      count: counts.great,
      dotColor: "bg-[#10B981]",
      numColor: "text-[#34D399]",
    },
    {
      label: "Good",
      count: counts.good,
      dotColor: "bg-[#60A5FA]",
      numColor: "text-[#60A5FA]",
    },
    {
      label: "Miss",
      count: counts.miss,
      dotColor: "bg-[#FF3B5C]",
      numColor: counts.miss > 0 ? "text-[#FF5C77]" : "text-[#94A3B8]",
    },
  ] as const;

  const otherDifficulties = (availableDifficulties ?? []).filter(
    (c) => c.difficulty !== difficulty,
  );
  const suggestedDifficulty =
    otherDifficulties.length > 0
      ? pickSuggestedDifficulty(
          availableDifficulties ?? [],
          difficulty,
          resultsSummary.accuracyPct,
        )
      : null;
  const showDifficultyPicker = Boolean(
    otherDifficulties.length > 0 && onSelectNextDifficulty,
  );
  const showNextDiff = Boolean(
    !showDifficultyPicker && nextDifficulty && onSelectNextDifficulty,
  );
  const showNextTrack = Boolean(nextTrackTitle && onSelectNextTrack);
  const showFullStageBar = Boolean(fullStage && onExit);

  return (
    <div
      role="region"
      aria-label="Chart completion results"
      className="absolute inset-0 z-20 bg-[#06080C] flex flex-col overflow-hidden"
    >
      {/* Quiet full-stage header (replaces busy 2-row live playback chrome) */}
      {showFullStageBar && onExit && (
        <header className="shrink-0 flex items-center justify-between gap-2 pt-[max(0.75rem,env(safe-area-inset-top))] pl-[max(1rem,env(safe-area-inset-left))] pr-[max(1rem,env(safe-area-inset-right))] pb-1">
          <button
            type="button"
            onClick={onExit}
            aria-label={exitLabel}
            className="min-h-[44px] px-2.5 -ml-2 rounded-xl text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.06] inline-flex items-center gap-1.5 text-sm font-medium cursor-pointer transition"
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

          <button
            type="button"
            disabled={downloading}
            onClick={onDownloadZip}
            title="Export this song & chart folder (.zip) for StepMania"
            className="min-h-[44px] px-3 -mr-1.5 rounded-xl text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.06] text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50 transition"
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
              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
              <polyline points="7 10 12 15 17 10" />
              <line x1="12" y1="15" x2="12" y2="3" />
            </svg>
            <span>{downloading ? "Exporting…" : "Export"}</span>
          </button>
        </header>
      )}

      {/* Calm, frameless results body using whitespace + typography instead of nested boxes */}
      <div
        className={`flex-1 min-h-0 overflow-y-auto flex flex-col ${
          fullStage
            ? "pl-[max(1rem,env(safe-area-inset-left))] pr-[max(1rem,env(safe-area-inset-right))] min-[360px]:pl-[max(1.25rem,env(safe-area-inset-left))] min-[360px]:pr-[max(1.25rem,env(safe-area-inset-right))] pb-[max(1.5rem,env(safe-area-inset-bottom))] pt-2"
            : "px-4 py-3"
        }`}
      >
        <div
          className={`my-auto w-full mx-auto ${
            fullStage
              ? "max-w-[400px] sm:max-w-[432px] space-y-6"
              : "max-w-[456px] space-y-3"
          }`}
        >
          {/* Hero: Song Title + Quiet Difficulty Label | Circular Grade Dial */}
          <div className="flex items-center justify-between gap-4">
            <div className="min-w-0 flex-1 space-y-1">
              {clearBadge && (
                <span
                  className={`inline-block px-2 py-0.5 rounded-md text-xs font-semibold leading-tight ${clearBadge.cls}`}
                >
                  {clearBadge.label}
                </span>
              )}
              <h3
                className={`${
                  fullStage ? "text-xl" : "text-base"
                } font-bold tracking-tight text-[#F8FAFC] truncate`}
              >
                {title}
              </h3>
              {difficulty && (
                <div
                  className={`inline-flex items-center gap-1.5 text-xs font-semibold ${DIFF_TEXT_COLORS[difficulty]}`}
                >
                  <span
                    className={`w-2 h-2 rounded-full shrink-0 ${DIFF_DOT_COLORS[difficulty]}`}
                    aria-hidden="true"
                  />
                  <span>{difficulty}</span>
                  {meter !== undefined && (
                    <span className="sc-mono">Lv {meter}</span>
                  )}
                </div>
              )}
            </div>

            <div
              role="img"
              className={`relative ${
                fullStage ? "w-[68px] h-[68px]" : "w-[56px] h-[56px]"
              } shrink-0 flex items-center justify-center`}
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
                className={`absolute inset-0 flex items-center justify-center ${
                  fullStage ? "text-[28px]" : "text-2xl"
                } font-black sc-mono leading-none ${theme.text}`}
              >
                {resultsSummary.grade}
              </span>
            </div>
          </div>

          {/* Open 3-Column Headline Stats (no card box) */}
          <div className="grid grid-cols-3 divide-x divide-white/[0.08]">
            <div className="pr-2 min-[360px]:pr-3 min-w-0">
              <div
                className={`${
                  fullStage
                    ? "text-lg min-[360px]:text-2xl"
                    : "text-base sm:text-lg"
                } font-extrabold sc-mono tabular-nums text-[#F8FAFC] leading-tight whitespace-nowrap`}
              >
                {clampedAcc.toFixed(1)}%
              </div>
              <div className="text-xs text-[#94A3B8] mt-0.5">Accuracy</div>
            </div>
            <div className="px-2 min-[360px]:px-3 text-center min-w-0">
              <div
                className={`${
                  fullStage
                    ? "text-lg min-[360px]:text-2xl"
                    : "text-base sm:text-lg"
                } font-extrabold sc-mono tabular-nums text-[#F8FAFC] leading-tight whitespace-nowrap`}
              >
                {resultsSummary.maxCombo}
                {resultsSummary.totalNotes > 0 && (
                  <span className="text-xs font-medium text-[#94A3B8]">
                    /{resultsSummary.totalNotes}
                  </span>
                )}
              </div>
              <div className="text-xs text-[#94A3B8] mt-0.5">Max Combo</div>
            </div>
            <div className="pl-2 min-[360px]:pl-3 text-right min-w-0">
              <div
                className={`${
                  fullStage
                    ? "text-base min-[360px]:text-xl"
                    : "text-sm sm:text-base"
                } font-bold sc-mono tabular-nums leading-tight whitespace-nowrap ${timingReadout.cls}`}
              >
                {timingReadout.value}
              </div>
              <div className="text-xs text-[#94A3B8] mt-0.5">
                {timingReadout.label}
              </div>
            </div>
          </div>

          {/* Flat Borderless Judgment Breakdown + Quiet Early/Late Balance */}
          <div
            className={`border-t border-white/[0.08] ${
              fullStage ? "pt-5 space-y-3.5" : "pt-2.5 space-y-2"
            }`}
          >
            {tapTotal > 0 && (
              <div
                aria-hidden="true"
                className="w-full h-1 rounded-full bg-white/[0.06] overflow-hidden flex gap-[1px]"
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

            <div
              className={`grid grid-cols-2 ${
                fullStage
                  ? "gap-x-4 min-[360px]:gap-x-7 gap-y-2 text-xs min-[360px]:text-[13px]"
                  : "gap-x-5 sm:gap-x-6 gap-y-1 text-xs"
              }`}
            >
              {judgmentRows.map((row) => (
                <div
                  key={row.label}
                  className="flex items-center justify-between gap-2"
                >
                  <span className="flex items-center gap-2 text-[#CBD5E1]">
                    <span
                      className={`w-1.5 h-1.5 rounded-full shrink-0 ${row.dotColor}`}
                      aria-hidden="true"
                    />
                    <span>{row.label}</span>
                  </span>
                  <span
                    className={`sc-mono tabular-nums font-semibold ${row.numColor}`}
                  >
                    {row.count}
                  </span>
                </div>
              ))}

              <div className="flex items-center justify-between gap-2">
                {holdTotal > 0 ? (
                  <>
                    <span className="flex items-center gap-2 text-[#CBD5E1]">
                      <span
                        className="w-1.5 h-1.5 rounded-full shrink-0 bg-[#34D399]"
                        aria-hidden="true"
                      />
                      <span>Holds</span>
                    </span>
                    <span className="sc-mono tabular-nums font-semibold whitespace-nowrap">
                      <span className="text-[#34D399]">
                        {resultsSummary.holdOkCount} OK
                      </span>
                      {resultsSummary.holdNgCount > 0 && (
                        <span className="text-[#FF5C77] ml-1">
                          {resultsSummary.holdNgCount} NG
                        </span>
                      )}
                    </span>
                  </>
                ) : (
                  <>
                    <span className="flex items-center gap-2 text-[#CBD5E1]">
                      <span
                        className="w-1.5 h-1.5 rounded-full shrink-0 bg-[#94A3B8]"
                        aria-hidden="true"
                      />
                      <span>Notes Hit</span>
                    </span>
                    <span className="sc-mono tabular-nums font-semibold text-[#F8FAFC]">
                      {hitsTotal}
                      <span className="text-[#94A3B8] font-normal">
                        /{tapTotal}
                      </span>
                    </span>
                  </>
                )}
              </div>
            </div>

            {earlyLateTotal > 0 && (
              <div className="pt-1 space-y-1.5">
                <div className="flex items-center justify-between text-xs sc-mono tabular-nums">
                  <span className="text-[#7DD3FC]">
                    Early {resultsSummary.earlyCount}
                  </span>
                  <span className="text-[#FBBF24]">
                    Late {resultsSummary.lateCount}
                  </span>
                </div>
                <div
                  aria-hidden="true"
                  className="relative h-[3px] w-full rounded-full bg-white/[0.08] overflow-hidden flex"
                >
                  <div
                    className="h-full bg-[#38BDF8]"
                    style={{ width: `${earlyPct}%` }}
                  />
                  <div
                    className="h-full bg-[#F59E0B]"
                    style={{ width: `${100 - earlyPct}%` }}
                  />
                  <div className="absolute left-1/2 top-0 bottom-0 w-[2px] -translate-x-1/2 bg-[#06080C]" />
                </div>
              </div>
            )}
          </div>

          {/* Actions: One Clear Primary CTA + Unboxed Difficulty Picker + Quiet Links */}
          <div className={fullStage ? "space-y-4 pt-1" : "space-y-2.5 pt-0.5"}>
            <button
              type="button"
              onClick={onPlayAgain}
              className={`btn-accent w-full ${
                fullStage ? "h-12 text-[15px]" : "h-10 sm:h-9 text-[13px]"
              } rounded-xl font-semibold inline-flex items-center justify-center gap-2 cursor-pointer`}
            >
              <svg
                width="15"
                height="15"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.3"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <polyline points="1 4 1 10 7 10" />
                <path d="M3.51 15a9 9 0 1 0 2.13-9.36L1 10" />
              </svg>
              <span>Play Again</span>
            </button>

            {showDifficultyPicker && onSelectNextDifficulty && (
              <div className={fullStage ? "space-y-2.5" : "space-y-1.5"}>
                <div className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 text-xs text-[#94A3B8]">
                  <span className="font-medium">Try a new difficulty</span>
                  {suggestedDifficulty && (
                    <span>Suggested: {suggestedDifficulty.difficulty}</span>
                  )}
                </div>
                <div
                  className={
                    otherDifficulties.length > 1
                      ? `grid grid-cols-1 min-[340px]:grid-cols-2 ${
                          fullStage ? "gap-2" : "gap-1.5"
                        }`
                      : "grid grid-cols-1 gap-1.5"
                  }
                >
                  {otherDifficulties.map((opt) => {
                    const isSuggested =
                      suggestedDifficulty?.difficulty === opt.difficulty;
                    return (
                      <button
                        key={opt.difficulty}
                        type="button"
                        onClick={() => onSelectNextDifficulty(opt.difficulty)}
                        className={`${
                          fullStage
                            ? "min-h-[44px] px-3"
                            : "min-h-[44px] sm:min-h-[34px] [@media(pointer:coarse)]:min-h-[44px] px-2.5"
                        } rounded-xl border text-xs font-semibold inline-flex items-center justify-between gap-1.5 cursor-pointer transition ${
                          isSuggested
                            ? DIFFICULTY_STYLES[opt.difficulty].active
                            : "border-white/[0.09] bg-transparent hover:bg-white/[0.05] hover:border-white/[0.18] text-[#CBD5E1] hover:text-[#F8FAFC]"
                        }`}
                      >
                        <span className="inline-flex items-center gap-1.5 min-w-0 truncate">
                          <span
                            className={`w-2 h-2 rounded-full shrink-0 ${DIFF_DOT_COLORS[opt.difficulty]}`}
                            aria-hidden="true"
                          />
                          <span className="truncate">{opt.difficulty}</span>
                        </span>
                        <span className="sc-mono text-xs shrink-0">
                          Lv {opt.meter}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {showNextDiff && nextDifficulty && onSelectNextDifficulty && (
              <button
                type="button"
                onClick={() =>
                  onSelectNextDifficulty(nextDifficulty.difficulty)
                }
                className={`w-full ${
                  fullStage
                    ? "min-h-[44px]"
                    : "min-h-[44px] sm:min-h-[34px] [@media(pointer:coarse)]:min-h-[44px]"
                } px-3 rounded-xl border border-white/[0.1] bg-transparent hover:bg-white/[0.05] text-xs font-semibold text-[#E2E8F0] inline-flex items-center justify-center gap-1.5 truncate cursor-pointer transition`}
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full shrink-0 ${DIFF_DOT_COLORS[nextDifficulty.difficulty]}`}
                  aria-hidden="true"
                />
                <span className="truncate">
                  Try {nextDifficulty.difficulty} Lv {nextDifficulty.meter}
                </span>
              </button>
            )}

            {/* Quiet borderless secondary links */}
            {(!showFullStageBar || showNextTrack) && (
              <div className="flex items-center justify-center gap-4 pt-0.5">
                {!showFullStageBar && (
                  <button
                    type="button"
                    disabled={downloading}
                    onClick={onDownloadZip}
                    title="Export this song & chart folder (.zip) for StepMania"
                    className="min-h-[40px] sm:min-h-[32px] px-3 rounded-lg text-xs font-medium text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.05] inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-50 transition"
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
                    >
                      <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                      <polyline points="7 10 12 15 17 10" />
                      <line x1="12" y1="15" x2="12" y2="3" />
                    </svg>
                    <span>{downloading ? "Exporting…" : "Export Chart"}</span>
                  </button>
                )}

                {showNextTrack && nextTrackTitle && onSelectNextTrack && (
                  <button
                    type="button"
                    onClick={onSelectNextTrack}
                    aria-label={`Next song: ${nextTrackTitle}`}
                    title={`Next song: ${nextTrackTitle}`}
                    className={`${
                      fullStage
                        ? "min-h-[44px]"
                        : "min-h-[44px] sm:min-h-[32px] [@media(pointer:coarse)]:min-h-[44px]"
                    } px-3 rounded-lg text-xs font-medium text-[#CBD5E1] hover:text-[#F8FAFC] hover:bg-white/[0.05] inline-flex items-center gap-1 whitespace-nowrap cursor-pointer transition`}
                  >
                    <span>Next Song</span>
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
                      className="shrink-0"
                    >
                      <polyline points="9 18 15 12 9 6" />
                    </svg>
                  </button>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
